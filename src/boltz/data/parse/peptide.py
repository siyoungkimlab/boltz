"""Decompose a peptide given as a single SMILES into residues.

A macrocycle, a stapled peptide or any peptidomimetic is often deposited and
handed around as one SMILES, with no sequence attached. This module reads the
peptide back out of it: it finds the backbone units, orders them along the
chain, works out which canonical amino acid each one is a version of, and says
which atoms belong to no residue at all.

What it is for: a ``peptide:`` input that behaves like a protein chain -- an MSA
searched on the inferred sequence, a trunk typed residue by residue -- while the
atoms stay the ones the SMILES describes, as for the single residues in
``noncanonical``. :func:`expand` is that wiring, and it does not interpret the
input itself: it rewrites a ``peptide:`` entity into a ``protein:`` entity whose
non-canonical residues are these fragments, plus a ligand entity for every
fragment bonded to no residue and a bond constraint for every cross-link. So
everything downstream sees input it already understood, and the only new thing
here is the reading.

The residues are named by boonza's ``pseudopeptide_units``, the same template
search that decides which atoms of a pseudopeptide keep the protein force field,
with its percentage rule turned on. Where boonza has nothing to say the
inference in :mod:`boltz.data.parse.noncanonical` answers instead.

How it works, and where it can be wrong:

* A backbone unit is ``N-CA-C(=O)``, the nitrogen trivalent and not imine-like
  and CA any sp3 carbon, so N-methylated, alpha-substituted and proline-like
  residues all match. The same pattern can in principle be found inside a side
  chain, which is why units are deduplicated by CA and why every atom's
  assignment is reported rather than assumed.
* Units are linked where one unit's carbonyl carbon is bonded to the next one's
  nitrogen. The links form a path for a linear peptide and a cycle for a
  macrocycle; a branch means the chain is not a simple sequence, and is
  reported as such instead of being guessed at.
* Each residue is cut out, capped back into a free amino acid -- the nitrogen
  regains its hydrogens and the carbonyl regains the hydroxyl the peptide bond
  consumed -- and handed to the inference in
  :mod:`boltz.data.parse.noncanonical`, which names the canonical residue it is
  a version of. The configuration at CA is compared with that residue's L form,
  so a D residue is reported as ``dX``.
* Atoms in no unit are grouped into connected components: a staple, a linker, a
  cap, a PEG arm. These are what a ``peptide:`` entity would hand over as
  bonded ligands rather than force into the sequence, because that is what they
  chemically are.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import click
import yaml
from rdkit import Chem

from boltz.data.parse import noncanonical as nc

logger = logging.getLogger(__name__)

#: A backbone unit: nitrogen, alpha carbon, carbonyl carbon, carbonyl oxygen.
#: Deliberately looser than :data:`noncanonical.BACKBONE_SMARTS`, which wants
#: the free acid: here the carbonyl is usually an amide, the next residue's.
UNIT_SMARTS = "[NX3;!$([NX3]=*)][CX4][CX3](=[OX1])"


@dataclass
class Residue:
    """One residue read out of the peptide."""

    index: int
    #: The canonical amino acid this residue is a version of, one letter, or
    #: "X" where nothing could be said. This is what an MSA would be searched
    #: with.
    letter: str
    #: How to write it in a sequence: the bare letter when it is that residue,
    #: ``d`` plus the letter for a D residue, or a label for anything else.
    token: str
    atoms: tuple[int, ...]
    backbone: tuple[int, int, int, int]
    smiles: str
    basis: str
    #: True when the side chain is exactly that canonical residue's.
    exact: bool
    #: Fingerprint similarity to the parent's side chain, where that is what
    #: chose it. None when the choice was structural, or when there was none.
    score: Optional[float]
    is_dextro: bool
    n_substituted: bool


@dataclass
class Decomposition:
    """What one peptide SMILES turned out to be."""

    sequence: str
    residues: list[Residue]
    cyclic: bool
    #: How many separate backbone runs there are. One is a chain; more means the
    #: SMILES holds several peptides, which no single sequence can describe.
    runs: int = 1
    #: Whether a backbone carbonyl feeds two nitrogens, or a nitrogen two
    #: carbonyls, so the residues do not form a line at all.
    branched: bool = False
    #: Connected components of atoms belonging to no residue, as atom indices.
    ligands: list[tuple[int, ...]] = field(default_factory=list)
    ligand_smiles: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    n_atoms: int = 0

    @property
    def assigned(self) -> int:
        return sum(len(r.atoms) for r in self.residues)

    @property
    def tokens(self) -> str:
        """The sequence as labels, so non-canonical residues stay visible."""
        return "".join(
            r.token if len(r.token) == 1 else f"[{r.token}]" for r in self.residues
        )


def _units(mol: Chem.Mol) -> list[tuple[int, int, int, int]]:
    """Backbone units, one per alpha carbon, in molecule order."""
    pattern = Chem.MolFromSmarts(UNIT_SMARTS)
    by_ca: dict[int, tuple[int, int, int, int]] = {}
    for n, ca, c, o in mol.GetSubstructMatches(pattern, uniquify=True):
        # One unit per CA. A CA matched twice means two candidate nitrogens,
        # which happens for a residue whose side chain carries an amide; the
        # first match is kept and the duplicate reported by the caller.
        by_ca.setdefault(ca, (n, ca, c, o))
    return [by_ca[ca] for ca in sorted(by_ca)]


def _order(
    mol: Chem.Mol, units: list[tuple[int, int, int, int]]
) -> tuple[list[int], bool, list[str], int, bool]:
    """Order units along the chain.

    Returns (order, cyclic, notes, runs, branched).
    """
    notes: list[str] = []
    branched = False
    n_of = {i: u[0] for i, u in enumerate(units)}
    c_of = {i: u[2] for i, u in enumerate(units)}
    n_owner = {u[0]: i for i, u in enumerate(units)}

    nxt: dict[int, int] = {}
    prev: dict[int, int] = {}
    for i in range(len(units)):
        for neighbour in mol.GetAtomWithIdx(c_of[i]).GetNeighbors():
            j = n_owner.get(neighbour.GetIdx())
            if j is None or j == i:
                continue
            if i in nxt or j in prev:
                branched = True
                notes.append(
                    f"residue {i + 1} or {j + 1} is branched at the backbone; "
                    f"the peptide is not a simple sequence"
                )
                continue
            nxt[i], prev[j] = j, i

    starts = [i for i in range(len(units)) if i not in prev]
    cyclic = not starts and bool(units)
    if cyclic:
        starts = [0]
    if len(starts) > 1:
        notes.append(
            f"{len(starts)} separate backbone runs; they are reported in order, "
            f"but a sequence needs one chain"
        )

    order: list[int] = []
    seen: set[int] = set()
    for start in starts:
        node = start
        while node is not None and node not in seen:
            order.append(node)
            seen.add(node)
            node = nxt.get(node)
    for i in range(len(units)):
        if i not in seen:
            order.append(i)
    _ = n_of
    return order, cyclic, notes, max(len(starts), 1), branched


def _claim_atoms(
    mol: Chem.Mol, units: list[tuple[int, int, int, int]]
) -> dict[int, int]:
    """{atom index -> unit index} for every atom a residue owns.

    A residue owns its backbone, everything hanging off CA that is not another
    residue's, and everything on its nitrogen, so an N-methyl or an N-terminal
    cap stays with the residue it substitutes.
    """
    backbone_of = {}
    for i, (n, ca, c, o) in enumerate(units):
        for atom in (n, ca, c, o):
            backbone_of[atom] = i

    # Breadth first from every residue at once, so each atom goes to the
    # residue it is nearest to. Walking out from one residue at a time instead
    # lets it cross a side-chain-to-side-chain bond and swallow its partner: a
    # disulfide is exactly that, so one cysteine claimed both sulfurs and came
    # out unrecognisable while the other lost its own. A staple or a
    # side-chain-to-side-chain amide does the same. Splitting a bridge by
    # distance gives each residue its own half, which is what it owns.
    owner: dict[int, int] = dict(backbone_of)
    frontier: list[tuple[int, int]] = []
    for i, (n, ca, c, o) in enumerate(units):
        for root in (ca, n):
            for neighbour in mol.GetAtomWithIdx(root).GetNeighbors():
                if neighbour.GetIdx() not in backbone_of:
                    frontier.append((neighbour.GetIdx(), i))
    while frontier:
        # One shell at a time, lowest residue index first so ties are settled
        # the same way every run.
        frontier.sort(key=lambda pair: pair[1])
        nxt: list[tuple[int, int]] = []
        for idx, i in frontier:
            if idx in owner:
                continue
            owner[idx] = i
            for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
                nidx = neighbour.GetIdx()
                if nidx not in owner:
                    nxt.append((nidx, i))
        frontier = nxt
    return owner


def _linker_rings(mol: Chem.Mol, backbone: set[int]) -> list[set[int]]:
    """Ring systems that hold no backbone atom, fused ones merged.

    Only these can be a crosslinker. Rings are filtered before being merged,
    not after: a macrocyclic peptide's backbone ring shares atoms with every
    ring fused to it, so merging first puts the staple and the backbone in one
    system, which then looks like a residue's own ring and is left alone. That
    is exactly how a triazine staple survived this test and took three residues
    down with it.
    """
    systems: list[set[int]] = []
    for ring in mol.GetRingInfo().AtomRings():
        ring_set = set(ring)
        if ring_set & backbone:
            continue
        overlapping = [s for s in systems if s & ring_set]
        for s in overlapping:
            systems.remove(s)
            ring_set |= s
        systems.append(ring_set)
    return systems


def _prune_shared_rings(
    mol: Chem.Mol,
    units: list[tuple[int, int, int, int]],
    owner: dict[int, int],
    order: list[int],
) -> list[str]:
    """Take a ring shared by two residues away from both. Edits ``owner``.

    Splitting a flexible bridge between the residues it joins is right: each
    cysteine of a disulfide keeps its own sulfur, and each half caps into a
    residue. A ring cannot be split that way. Half an aromatic ring will not
    sanitize, let alone kekulize, so the residue cannot be capped at all and is
    lost -- which is what a triazine or an aryl staple does to every residue it
    joins.

    Such a ring system is not part of any one residue: it is a crosslinker, and
    what it chemically is, is a separate molecule bonded to several side chains.
    So it is un-owned here and leaves as a fragment, which ``expand`` hands over
    as a ligand with a bond constraint to each residue it touches. A ring that
    holds a backbone atom is a residue's own -- proline's, and every N-C ring of
    a cyclized backbone -- and is never taken away.
    """
    notes: list[str] = []
    backbone = {atom for unit in units for atom in unit}
    for system in _linker_rings(mol, backbone):
        owners = {owner[a] for a in system if a in owner}
        if len(owners) < 2:  # noqa: PLR2004
            continue
        for atom in system:
            owner.pop(atom, None)
        # owner is keyed by unit, and units are numbered as the SMILES writes
        # them; a residue's position is where the chain puts it.
        position = {unit: index for index, unit in enumerate(order, start=1)}
        notes.append(
            f"a ring of {len(system)} atoms is shared by residues "
            f"{sorted(position[o] for o in owners)}; it is held out of all of "
            f"them and handed over as a ligand bonded to each"
        )

    # Anything a residue reached only through that ring is now stranded: it
    # would make the residue's fragment two disconnected pieces. Keep only what
    # is still connected to the backbone.
    for i, unit in enumerate(units):
        mine = {a for a, who in owner.items() if who == i}
        keep = {unit[0], unit[1], unit[2], unit[3]} & mine
        stack = list(keep)
        while stack:
            idx = stack.pop()
            for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
                nidx = neighbour.GetIdx()
                if nidx in mine and nidx not in keep:
                    keep.add(nidx)
                    stack.append(nidx)
        for atom in mine - keep:
            owner.pop(atom, None)
    return notes


#: An acyl group on a backbone nitrogen: the carbonyl carbon, its oxygen, and
#: at most one carbon beyond. Formyl and acetyl, which are caps; nothing longer,
#: because an N-acyl of any size is not a cap the CCD has a code for.
_ACYL = {2: "FOR", 3: "ACE"}


def _prune_terminal_acyl(
    mol: Chem.Mol,
    units: list[tuple[int, int, int, int]],
    owner: dict[int, int],
    order: list[int],
    cyclic: bool,
) -> list[str]:
    """Take an N-terminal formyl or acetyl away from the residue. Edits ``owner``.

    ``_claim_atoms`` walks out from the nitrogen as well as from CA, so that an
    N-methyl stays with the residue it substitutes -- which is right, because a
    methyl is part of that residue. An acetyl is not: it is a cap, the CCD has a
    code for it, and a deposition gives it a residue of its own. Left where the
    walk puts it, the first residue comes out as N-acetyl-leucine rather than
    leucine with a cap, the chain is one position short of the deposited one,
    and nothing downstream pairs.

    So it is un-owned here and leaves as a fragment, which :func:`_terminal`
    recognises and ``expand`` writes as ``[ACE]`` or ``[FOR]``.
    """
    if cyclic or not order:
        return []
    first = units[order[0]]
    nitrogen, alpha = first[0], first[1]
    backbone = {atom for unit in units for atom in unit}
    for neighbour in mol.GetAtomWithIdx(nitrogen).GetNeighbors():
        carbon = neighbour.GetIdx()
        if carbon in backbone or neighbour.GetAtomicNum() != 6:
            continue
        rest = [a for a in neighbour.GetNeighbors() if a.GetIdx() != nitrogen]
        oxygens = [a for a in rest if a.GetAtomicNum() == 8
                   and mol.GetBondBetweenAtoms(carbon, a.GetIdx()).GetBondTypeAsDouble() == 2]
        others = [a for a in rest if a.GetAtomicNum() > 1 and a not in oxygens]
        if len(oxygens) != 1 or len(others) > 1:
            continue
        group = {carbon, oxygens[0].GetIdx()}
        if others:
            tail = others[0]
            # Only a terminal carbon: anything further is a chain, not a cap.
            if tail.GetAtomicNum() != 6 or any(
                a.GetIdx() != carbon and a.GetAtomicNum() > 1 for a in tail.GetNeighbors()
            ):
                continue
            group.add(tail.GetIdx())
        if any(a in backbone for a in group):
            continue
        for atom in group:
            owner.pop(atom, None)
        _ = alpha
        return [
            f"the chain begins with an {_ACYL[len(group)].lower()} group, "
            f"carried as a cap rather than as part of residue 1"
        ]
    return []


def _fragment_mol(mol: Chem.Mol, group: tuple[int, ...]) -> Optional[Chem.Mol]:
    """One connected group of atoms as a molecule of its own.

    Written out and re-read rather than handed over as a fragment: the ligand
    entity it becomes is a SMILES string, and this is the string.
    """
    rw = Chem.RWMol(mol)
    for idx in sorted(set(range(mol.GetNumAtoms())) - set(group), reverse=True):
        rw.RemoveAtom(idx)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:  # noqa: BLE001
        return None
    return out


def _capped(mol: Chem.Mol, atoms: set[int], c_idx: int) -> Optional[Chem.Mol]:
    """The residue as a free amino acid: its carbonyl regains a hydroxyl.

    The nitrogen needs nothing done to it -- cutting the bond to the previous
    residue leaves an open valence that RDKit fills with hydrogens -- but the
    carbonyl carbon would become an aldehyde rather than an acid, and then no
    backbone would be found in it at all.
    """
    # The hydrogen counts are left exactly as they are. Clearing them to let
    # RDKit refill the cut valences also strips the hydrogen off an aromatic
    # nitrogen -- tryptophan's and histidine's -- and the ring then cannot be
    # kekulized at all, so the residue is dropped. An open valence left by
    # RemoveAtom is filled implicitly anyway.
    rw = Chem.RWMol(mol)
    rw.GetAtomWithIdx(c_idx).SetIntProp("_carbonyl", 1)
    for idx in sorted(set(range(mol.GetNumAtoms())) - atoms, reverse=True):
        rw.RemoveAtom(idx)
    carbonyl = next(
        (a.GetIdx() for a in rw.GetAtoms() if a.HasProp("_carbonyl")), None
    )
    if carbonyl is None:
        return None
    oxygen = rw.AddAtom(Chem.Atom(8))
    rw.AddBond(carbonyl, oxygen, Chem.BondType.SINGLE)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:  # noqa: BLE001
        return None
    return out


def _configuration(mol: Chem.Mol, ca: int) -> Optional[str]:
    """The CIP label at CA, or None if RDKit will not assign one."""
    Chem.AssignStereochemistry(
        mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
    )
    return dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False)).get(ca)


_L_CONFIG: dict[str, Optional[str]] = {}


def _l_configuration(letter: str) -> Optional[str]:
    """The CIP label at CA of that residue's L form, cached."""
    if letter not in _L_CONFIG:
        smiles = nc.CANONICAL_AA.get(letter)
        if smiles is None:
            _L_CONFIG[letter] = None
        else:
            ref = Chem.MolFromSmiles(smiles)
            _L_CONFIG[letter] = _configuration(
                ref, nc.find_backbone(ref, f"canonical {letter}").ca
            )
    return _L_CONFIG[letter]


def decompose(smiles: str) -> Decomposition:
    """Read the peptide out of ``smiles``."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"RDKit cannot parse the SMILES {smiles!r}"
        raise nc.NonCanonicalError(msg)

    notes: list[str] = []
    units = _units(mol)
    if not units:
        msg = (
            "no backbone unit (N-CA-C=O) found, so this is not a peptide as far "
            "as this can tell"
        )
        raise nc.NonCanonicalError(msg)

    order, cyclic, order_notes, runs, branched = _order(mol, units)
    notes.extend(order_notes)
    owner = _claim_atoms(mol, units)
    notes.extend(_prune_shared_rings(mol, units, owner, order))
    notes.extend(_prune_terminal_acyl(mol, units, owner, order, cyclic))

    residues: list[Residue] = []
    for position, unit_idx in enumerate(order, start=1):
        n, ca, c, o = units[unit_idx]
        atoms = {idx for idx, who in owner.items() if who == unit_idx}
        capped = _capped(mol, atoms, c)

        letter, token, basis, exact, dextro = "X", "X", "could not be capped", False, False
        score = None
        frag_smiles = ""
        if capped is not None:
            frag_smiles = Chem.MolToSmiles(capped)
            try:
                backbone = nc.find_backbone(capped, f"residue {position}")
                letter, score, _, basis = nc.closest_amino_acid(capped, backbone)
                side = nc._side_chain(capped, backbone)  # noqa: SLF001
                exact = basis.startswith("its side chain is")
                config = _configuration(capped, backbone.ca)
                reference = _l_configuration(letter)
                dextro = bool(config and reference and config != reference)
                token = letter if exact and not dextro else (
                    f"d{letter}" if dextro and exact else f"X{position}"
                )
                _ = side
            except nc.NonCanonicalError as exc:
                letter, token, basis = "X", "X", str(exc).split(":", 1)[-1].strip()

        n_sub = any(
            neighbour.GetIdx() not in (ca,)
            and neighbour.GetAtomicNum() == 6
            and owner.get(neighbour.GetIdx()) == unit_idx
            for neighbour in mol.GetAtomWithIdx(n).GetNeighbors()
        )
        residues.append(
            Residue(
                index=position,
                letter=letter,
                token=token,
                atoms=tuple(sorted(atoms)),
                backbone=(n, ca, c, o),
                smiles=frag_smiles,
                basis=basis,
                exact=exact,
                score=score,
                is_dextro=dextro,
                n_substituted=n_sub,
            )
        )

    # Everything no residue claimed, as connected components.
    leftover = set(range(mol.GetNumAtoms())) - set(owner)
    components: list[tuple[int, ...]] = []
    while leftover:
        seed = leftover.pop()
        group, stack = {seed}, [seed]
        while stack:
            idx = stack.pop()
            for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
                nidx = neighbour.GetIdx()
                if nidx in leftover:
                    leftover.discard(nidx)
                    group.add(nidx)
                    stack.append(nidx)
        components.append(tuple(sorted(group)))
    components.sort()

    ligand_smiles = [
        Chem.MolFragmentToSmiles(mol, atomsToUse=list(group), canonical=True)
        for group in components
    ]
    if components:
        notes.append(
            f"{len(components)} segment(s) belong to no residue "
            f"({sum(len(g) for g in components)} atoms)"
        )

    return Decomposition(
        sequence="".join(r.letter for r in residues),
        residues=residues,
        cyclic=cyclic,
        runs=runs,
        branched=branched,
        ligands=components,
        ligand_smiles=ligand_smiles,
        notes=notes,
        n_atoms=mol.GetNumAtoms(),
    )
#: How much of a template boonza has to cover before its name for a residue is
#: used, handed to :func:`boonza.gaff.pseudopeptide_units` as ``partial``.
#:
#: boonza without the rule names only whole templates and ALA/GLY/PRO
#: backbones, which on the PRETZEL peptides leaves four fifths of the residues
#: unnamed or called alanine. The rule earns its keep below 0.7, and 0.5 is
#: where it stops improving; a residue it still cannot name falls through to
#: this module's own inference, which is what the single-residue path uses.
MATCH_THRESHOLD = 0.5

#: Written into the sequence for a residue that could not be read at all: the
#: chain keeps its length and the alignment its register, but the residue is
#: built from the CCD's UNK and the atoms the SMILES gave are lost. Only a
#: residue whose fragment will not cap or carry a backbone gets here.
UNREADABLE = "X"


def _canonical(smiles: Optional[str]) -> Optional[str]:
    """``smiles`` as RDKit writes it, so two spellings can be compared."""
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else Chem.MolToSmiles(mol)


def _plain_residue(residue: Residue, letter: str) -> Optional[str]:
    """How to write this residue if it needs no SMILES: "A", "dA", or None.

    The test is molecular identity, not similarity: the fragment is compared
    with the free amino acid it would have to be, stereochemistry included.
    That is what makes it safe to throw the atoms away and let the CCD supply
    them -- an N-methylated or alpha-substituted residue fails it, as it must,
    and so does a residue whose configuration is not the one being claimed.
    Glycine passes it, which "has an identical side chain" cannot say: it has
    no side chain to be identical.
    """
    fragment = _canonical(residue.smiles)
    if fragment is None:
        return None
    if fragment == _canonical(nc.CANONICAL_AA.get(letter)):
        return letter
    mirrored = nc.BUILTIN_RESIDUES.get(f"d{letter}")
    if mirrored and fragment == _canonical(mirrored["smiles"]):
        return f"d{letter}"
    return None


#: How :func:`noncanonical.closest_amino_acid` says it knows, strongest first.
#: Coupled to the wording of that function's ``basis``, which is why it is read
#: in one place only.
_IDENTICAL = "its side chain is"
_CONTAINS = "its side chain contains"


def _parent(
    residue: Residue, from_boonza: Optional[tuple[str, str]]
) -> tuple[str, str]:
    """The letter to type a residue as, and the evidence for it.

    boonza does the matching, as the templates are what a force field would use
    and agreeing with them is worth something -- but not ahead of a fact. Its
    whole-template match and an identical side chain are both facts and agree
    wherever both exist. A canonical side chain found entire inside the fragment
    is also a fact; boonza's percentage rule, at the 50% it needs to be useful
    at all, is not, and ranking by coverage makes it prefer the smaller
    template: it reads a guanidine as a histidine because five of imidazolium's
    six heavy atoms is a better fraction than five of arginine's seven. So
    containment is taken first and the percentage rule fills in behind it, which
    is also the order the two measure in on the PRETZEL peptides.

    What is left is two pieces of weak evidence, a similarity and a coverage,
    on scales that cannot be compared. They are separated by the similarity
    this fork already treats as the line between a resemblance and a guess:
    above it the similarity decides, below it there is nothing to defend and
    the template coverage is taken instead.
    """
    mine = (residue.letter, f"inferred here, {residue.basis}")
    if residue.basis.startswith(_IDENTICAL):
        return mine
    if from_boonza and from_boonza[1].startswith("boonza residue"):
        return from_boonza
    if residue.basis.startswith(_CONTAINS):
        return mine
    if residue.score is not None and residue.score >= nc.MIN_SIMILARITY:
        return mine
    return from_boonza or mine


#: Positions per block of the written-over-aligned view. Twenty keeps a block
#: inside a terminal: the widest column a residue needs is six characters.
_BLOCK = 20


def _written(unit: str) -> str:
    """One residue as the sequence spells it.

    A built-in name is written bare, which is what it is for: ``dA`` and ``pS``
    cannot be read as two residues, a lower-case letter being no amino acid.
    Everything else is bracketed, including a label short enough to read bare:
    ``X1`` beside ``[X10]`` in one sequence looks like a different kind of thing.
    """
    if len(unit) == 1 or unit in nc.BUILTIN_RESIDUES:
        return unit
    return f"[{unit}]"


def _columns(units: list[str], aligned: str) -> list[str]:
    """The sequence as written above the sequence as aligned, column by column.

    The two strings are not the same length -- a label is several characters and
    its parent is one -- so printed one under the other they line up nowhere and
    invite exactly the wrong reading. One column per residue is the point of
    showing them together.
    """
    written = [_written(unit) for unit in units]
    lines: list[str] = []
    for start in range(0, len(written), _BLOCK):
        block = range(start, min(start + _BLOCK, len(written)))
        cells = [
            (str(index + 1), written[index], aligned[index]) for index in block
        ]
        widths = [max(len(a), len(b), len(c)) for a, b, c in cells]
        for row, label in enumerate(("pos", "written", "aligned")):
            packed = " ".join(
                cell[row].rjust(width) for cell, width in zip(cells, widths)
            )
            lines.append(f"  {label:>7}  {packed}")
        lines.append("")
    return lines[:-1]


def _aligned(units: list[str], noncanonical: dict[str, dict]) -> str:
    """The sequence an MSA is searched with: every label is its parent.

    Worked out the same way :func:`noncanonical.resolve` will when the rewritten
    entity is parsed, rather than by calling it: resolving builds and embeds
    every residue again, and this is a string.
    """
    letters = []
    for unit in units:
        if unit in noncanonical:
            entry = noncanonical[unit]
            letters.append(entry.get("align_as") or entry["parent"])
        elif unit in nc.BUILTIN_RESIDUES:
            letters.append(nc.BUILTIN_RESIDUES[unit]["parent"])
        elif unit in nc.BUILTIN_CAPS or unit in nc.CAP_CODES:
            letters.append("X")
        else:
            letters.append(unit)
    return "".join(letters)


def _boonza_names(
    smiles: str, residues: list[Residue], threshold: float
) -> dict[int, tuple[str, str]]:
    """Name each residue with boonza, as ``{position: (letter, basis)}``.

    The matching is boonza's ``pseudopeptide_units``, the same pass a
    ``gaff2_patch(pseudopeptide=...)`` uses to decide which atoms keep the
    protein force field, with the percentage rule turned on. Residues it
    reports as a backbone or a cap are left out: it has found no side chain to
    name, which is not the same as naming one.
    """
    try:
        import boonza
        from boonza.gaff import pseudopeptide_units
    except ImportError as exc:  # pragma: no cover - a dependency, not a path
        msg = (
            "a peptide: entity needs boonza to name its residues, and boonza "
            "cannot be imported. It is a dependency of this package, so this "
            "means the environment is incomplete: pip install -e . in the "
            "boltz checkout, or pip install 'boonza @ "
            "git+https://github.com/siyoungkimlab/boonza'."
        )
        raise nc.NonCanonicalError(msg) from exc

    from boltz.data import const

    system = boonza.from_smiles(smiles, name="PEP")
    units = pseudopeptide_units(system, partial=threshold)
    by_ca = {u["backbone"]["CA"]: u for u in units if u["backbone"]}

    out: dict[int, tuple[str, str]] = {}
    for residue in residues:
        unit = by_ca.get(residue.backbone[1])
        if unit is None or unit["match"] not in ("residue", "partial"):
            continue
        letter = const.prot_token_to_letter.get(unit["family"])
        if not letter or letter == "X":
            continue
        basis = f"boonza {unit['match']} match to {unit['template']}"
        if unit["match"] == "partial":
            basis += f" ({unit['coverage']:.0%} of its heavy atoms)"
        out[residue.index] = (letter, basis)
    return out


def _atom_names(
    mol: Chem.Mol, residue: Residue, built: nc.NonCanonicalResidue
) -> dict[int, str]:
    """``{atom index in the whole peptide: its name in the built residue}``.

    Needed to write a cross-link as a bond constraint, which names its atoms.
    The built residue is a re-parse of the fragment's SMILES with hydrogens
    added and its atoms renumbered, so the indices are not the fragment's: the
    fragment is matched into it instead. Symmetric atoms may match either way
    round, which costs nothing -- they are the same atom to the model.
    """
    capped = _capped(mol, set(residue.atoms), residue.backbone[2])
    if capped is None:
        return {}
    match = built.mol.GetSubstructMatch(capped)
    if len(match) != capped.GetNumAtoms():
        return {}
    names: dict[int, str] = {}
    for position, original in enumerate(sorted(residue.atoms)):
        atom = built.mol.GetAtomWithIdx(match[position])
        if atom.HasProp("name"):
            names[original] = atom.GetProp("name")
    return names


def _ligand_names(
    smiles: str, group: tuple[int, ...], fragment: Chem.Mol
) -> dict[int, str]:
    """``{atom index in the whole peptide: its name as a ligand}``.

    The parser re-reads the SMILES written out here and names its atoms from
    their canonical ranks, so the names are reproduced by doing the same to the
    same string, through the parser's own function rather than a copy of it.
    """
    from boltz.data.parse.schema import ligand_atom_names

    reparsed = Chem.MolFromSmiles(smiles)
    if reparsed is None:
        return {}
    match = reparsed.GetSubstructMatch(fragment)
    if len(match) != fragment.GetNumAtoms():
        return {}
    # AddHs appends, so a heavy atom keeps its index and its name with it.
    names = ligand_atom_names(Chem.AddHs(reparsed), smiles)
    return {
        original: names[match[position]]
        for position, original in enumerate(sorted(group))
    }


def _cross_links(
    mol: Chem.Mol, decomposition: Decomposition
) -> list[tuple[int, int, int, int]]:
    """Bonds between two residues that the chain itself does not imply.

    A polymer's backbone connectivity is implicit in residue order, and a
    head-to-tail closure is what ``cyclic`` means, so neither is returned. What
    is left is every staple, disulfide and side-chain lactam, which has to be
    declared or the two halves are predicted as unconnected fragments.
    """
    owner: dict[int, int] = {}
    for residue in decomposition.residues:
        for atom in residue.atoms:
            owner[atom] = residue.index

    implicit = set()
    chain = decomposition.residues
    for before, after in zip(chain, chain[1:]):
        implicit.add(frozenset((before.backbone[2], after.backbone[0])))
    if decomposition.cyclic and len(chain) > 1:
        implicit.add(frozenset((chain[-1].backbone[2], chain[0].backbone[0])))

    links = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        residue_i, residue_j = owner.get(i), owner.get(j)
        if residue_i is None or residue_j is None or residue_i == residue_j:
            continue
        if frozenset((i, j)) in implicit:
            continue
        links.append((residue_i, i, residue_j, j))
    return links


def terminal_of(
    mol: Chem.Mol, group: tuple[int, ...], decomposition: Decomposition
) -> Optional[int]:
    """Which residue a one-atom terminal group hangs off, by position."""
    carbonyl = {r.backbone[2]: r.index for r in decomposition.residues}
    for idx in group:
        for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
            if neighbour.GetIdx() in carbonyl:
                return carbonyl[neighbour.GetIdx()]
    return None


def _terminal(  # noqa: PLR0911
    mol: Chem.Mol, group: tuple[int, ...], decomposition: Decomposition
) -> Optional[str]:
    """What a one-atom fragment hanging off a carbonyl carbon really is.

    ``_claim_atoms`` walks out from CA and from the nitrogen, so what sits on
    the far side of the last residue's carbonyl carbon belongs to no residue:
    for a peptide written as a free acid that is the hydroxyl, and for the far
    commoner C-terminal amide it is the nitrogen. Neither is a ligand.

    Returns "acid", "amide", the cap's code for an N-terminal acyl, or None if
    the fragment is a molecule in its own right. The hydroxyl is dropped: every residue is capped back into a free
    acid anyway, and its OXT is flagged as leaving, which is what boltz does
    with a protein C-terminus regardless. The amide becomes an NH2 cap, which
    is what it is.
    """
    if len(group) in _ACYL:
        # An acyl group _prune_terminal_acyl took off the first nitrogen.
        nitrogens = {r.backbone[0] for r in decomposition.residues}
        attached = {
            n.GetIdx()
            for idx in group
            for n in mol.GetAtomWithIdx(idx).GetNeighbors()
            if n.GetIdx() not in group
        }
        if attached <= nitrogens and len(attached) == 1:
            return _ACYL[len(group)]
    if len(group) != 1:
        return None
    atom = mol.GetAtomWithIdx(group[0])
    carbonyls = {r.backbone[2] for r in decomposition.residues}
    neighbours = [n.GetIdx() for n in atom.GetNeighbors()]
    if len(neighbours) != 1 or neighbours[0] not in carbonyls:
        return None
    if atom.GetAtomicNum() == 8:
        return "acid"
    if atom.GetAtomicNum() == 7:
        return "amide"
    return None


def _free_ids(taken: set[str], how_many: int) -> list[str]:
    """Chain ids for the fragments a peptide hands over as ligands."""
    out: list[str] = []
    candidates = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
    candidates += [f"L{n}" for n in range(1, 100)]
    for candidate in candidates:
        if len(out) == how_many:
            break
        if candidate not in taken:
            out.append(candidate)
            taken.add(candidate)
    if len(out) != how_many:
        msg = "no chain ids left for the peptide's non-peptidic fragments"
        raise nc.NonCanonicalError(msg)
    return out


def expand(
    spec: dict, taken: set[str], threshold: Optional[float] = None
) -> tuple[list[dict], list[dict], list[str]]:
    """One ``peptide:`` entity as entities the rest of the parser knows.

    Returns ``(items, constraints, notes)``. The peptide becomes a protein
    entity whose sequence is the one read out of the SMILES, with every residue
    that is not plainly a canonical amino acid carried as a non-canonical
    residue under that entity -- so the MSA is searched on the inferred
    sequence and the trunk typed residue by residue, while the atoms stay the
    SMILES's own. Disconnected fragments become ligand entities and every
    cross-link becomes a bond constraint.
    """
    if "smiles" not in spec:
        msg = f"a peptide: entity needs a 'smiles' entry, got keys {sorted(spec)}"
        raise nc.NonCanonicalError(msg)
    smiles = str(spec["smiles"])
    ids = spec["id"]
    ids = [ids] if isinstance(ids, str) else list(ids)

    decomposition = decompose(smiles)
    mol = Chem.MolFromSmiles(smiles)
    notes = list(decomposition.notes)

    # One entity is one chain. Two backbone runs in one SMILES are two
    # peptides, and a branched backbone is not a sequence at all; either would
    # come out as a plausible-looking chain that is not the molecule given, so
    # neither is guessed at.
    if decomposition.runs > 1 or decomposition.branched:
        what = (
            f"{decomposition.runs} separate backbone runs"
            if decomposition.runs > 1
            else "a branched backbone"
        )
        msg = (
            f"the SMILES has {what}, which one chain cannot describe. Give each "
            f"chain as its own peptide: entity and declare what joins them "
            f"under 'constraints' as a bond."
        )
        raise nc.NonCanonicalError(msg)

    named = _boonza_names(
        smiles,
        decomposition.residues,
        MATCH_THRESHOLD if threshold is None else threshold,
    )
    linked = {
        position
        for link in _cross_links(mol, decomposition)
        for position in (link[0], link[2])
    }
    # A fragment bonds into a residue too -- a staple that was held out of a
    # shared ring, a cap. If that lands anywhere but the backbone, the residue
    # has to stay as its own atoms so the bond can name one.
    owner_of_atom = {
        atom: residue.index
        for residue in decomposition.residues
        for atom in residue.atoms
    }
    unowned = set(range(mol.GetNumAtoms())) - set(owner_of_atom)
    backbone_atoms = {a for r in decomposition.residues for a in r.backbone}
    for bond in mol.GetBonds():
        ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for atom, other in (ends, ends[::-1]):
            if atom in owner_of_atom and other in unowned and atom not in backbone_atoms:
                linked.add(owner_of_atom[atom])

    # Which residues end in a free acid: their hydroxyl stays, because at the
    # end of a chain nothing leaves. Read before the residues are built, since
    # it changes how one of them is built.
    acid_at: set[Optional[int]] = set()
    for group in decomposition.ligands:
        if _terminal(mol, group, decomposition) == "acid":
            acid_at.add(terminal_of(mol, group, decomposition))

    units: list[str] = []
    noncanonical: dict[str, dict] = {}
    builds: dict[int, nc.NonCanonicalResidue] = {}
    unreadable: list[int] = []
    #: One row per residue for the report: (as written, typed as, atoms, why).
    table: list[tuple[str, str, int, str]] = []

    for residue in decomposition.residues:
        letter, basis = _parent(residue, named.get(residue.index))
        # A cross-linked residue stays a non-canonical residue even when its
        # side chain is a canonical one, because the constraint has to name the
        # atom the link lands on and these are the atoms this module named. A
        # CCD residue's names would have to be inferred all over again.
        if residue.index not in linked and residue.index not in acid_at:
            plain = _plain_residue(residue, letter)
            if plain is not None:
                units.append(plain)
                table.append(
                    (
                        _written(plain),
                        letter,
                        len(residue.atoms),
                        "identical to the free amino acid"
                        if len(plain) == 1
                        else "identical to its D form",
                    )
                )
                continue

        label = f"X{residue.index}"
        entry = {"smiles": residue.smiles, "parent": letter}
        if residue.index in acid_at:
            entry["keep_ox"] = True
        try:
            builds[residue.index] = nc.build(label, dict(entry))
        except nc.NonCanonicalError as exc:
            notes.append(
                f"residue {residue.index} could not be built as a residue "
                f"({exc}); it is {UNREADABLE} in the sequence and its atoms "
                f"are the CCD's unknown residue, not the ones given"
            )
            unreadable.append(residue.index)
            units.append(UNREADABLE)
            table.append(
                (UNREADABLE, "X", len(residue.atoms), f"could not be read: {exc}")
            )
            continue
        units.append(label)
        noncanonical[label] = entry
        table.append((_written(label), letter, len(residue.atoms), basis))

    # The fragments first: one of them may be a C-terminal amide, which is a
    # cap and so belongs in the sequence before it is written out.
    fragments: list[tuple[tuple[int, ...], str, Chem.Mol]] = []
    for group in decomposition.ligands:
        kind = _terminal(mol, group, decomposition)
        if kind == "acid":
            continue
        # A terminal acyl or amide is a cap chemically, and BUILTIN_CAPS has a
        # code for each -- but those codes are CCD components, and a peptide:
        # entity is given nothing but a SMILES. Writing [ACE] here would put the
        # CCD's three atoms in the structure instead of the three the SMILES
        # describes, which is a different molecule arriving by the back door. So
        # a cap leaves as what it is: a fragment of the given molecule, handed
        # over as a ligand with a bond to the residue it caps, exactly as a
        # staple is. The codes stay available to a sequence written by hand,
        # where asking for a component is the point.
        fragment = _fragment_mol(mol, group)
        if fragment is None:
            msg = (
                f"a fragment of {len(group)} atoms belongs to no residue and "
                f"will not stand on its own as a molecule, so it can neither be "
                f"a residue nor a ligand. The SMILES cannot be read as a peptide."
            )
            raise nc.NonCanonicalError(msg)
        fragments.append((group, Chem.MolToSmiles(fragment), fragment))

    sequence = "".join(_written(unit) for unit in units)

    protein: dict = {"id": spec["id"], "sequence": sequence}
    if noncanonical:
        protein["noncanonical"] = noncanonical
    for passed in ("msa", "cyclic"):
        if passed in spec:
            protein[passed] = spec[passed]
    if "cyclic" not in protein and decomposition.cyclic:
        protein["cyclic"] = True
        notes.append("the backbone closes on itself, so the chain is cyclic")

    items: list[dict] = [{"protein": protein}]
    #: {atom index -> (chain id, atom name)} for every atom handed over as part
    #: of a ligand, so a bond into one can be declared.
    in_fragment: dict[int, tuple[str, Optional[str]]] = {}
    for fragment_id, (group, smiles_out, fragment) in zip(
        _free_ids(taken, len(fragments)), fragments
    ):
        items.append({"ligand": {"id": fragment_id, "smiles": smiles_out}})
        names = _ligand_names(smiles_out, group, fragment)
        for atom in group:
            in_fragment[atom] = (fragment_id, names.get(atom))
        notes.append(
            f"chain {fragment_id}: {len(group)} atoms belonging to no residue, "
            f"handed over as a ligand ({smiles_out})"
        )

    names_in: dict[int, dict[int, str]] = {}

    #: N, CA, C, O of each residue by position, which are named the same in a
    #: residue built here and in one the CCD supplies.
    backbone_names = {
        (residue.index, atom): name
        for residue in decomposition.residues
        for atom, name in zip(residue.backbone, ("N", "CA", "C", "O"))
    }

    def named(position: int, atom: int) -> Optional[str]:
        """The atom's name in residue ``position``, or None if it has none."""
        if position not in builds:
            # A residue written as a plain letter is built from the canonical
            # template, so this module never named its atoms -- but a cap or a
            # link that lands on its backbone needs no inference: N, CA, C and O
            # are those atoms in any residue. Anything else on such a residue
            # cannot be named, and the bond is declined rather than guessed.
            return backbone_names.get((position, atom))
        if position not in names_in:
            names_in[position] = _atom_names(
                mol, decomposition.residues[position - 1], builds[position]
            )
        return names_in[position].get(atom)

    constraints: list[dict] = []

    Atom = tuple[str, int, Optional[str]]

    def declare(one: Atom, two: Atom, what: str) -> None:
        """Declare one bond, or say why it could not be."""
        if one[2] is None or two[2] is None:
            notes.append(
                f"{what} could not be named, so it is NOT declared and the two "
                f"ends will be predicted unconnected"
            )
            return
        constraints.append(
            {"bond": {"atom1": list(one), "atom2": list(two)}}
        )
        notes.append(f"{what}, declared as a bond constraint")

    for residue_i, atom_i, residue_j, atom_j in _cross_links(mol, decomposition):
        for chain_id in ids:
            declare(
                (chain_id, residue_i, named(residue_i, atom_i)),
                (chain_id, residue_j, named(residue_j, atom_j)),
                f"cross-link {residue_i}:{named(residue_i, atom_i)} - "
                f"{residue_j}:{named(residue_j, atom_j)}",
            )

    # A fragment is a ligand with a bond to every residue it was cut from --
    # a staple, most often -- and without these the residues and the staple are
    # predicted as separate molecules that happen to be nearby.
    owner_of = {
        atom: residue.index
        for residue in decomposition.residues
        for atom in residue.atoms
    }
    for bond in mol.GetBonds():
        ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        for atom, other in (ends, ends[::-1]):
            if atom not in owner_of or other not in in_fragment:
                continue
            position = owner_of[atom]
            fragment_id, fragment_name = in_fragment[other]
            for chain_id in ids:
                declare(
                    (chain_id, position, named(position, atom)),
                    (fragment_id, 1, fragment_name),
                    f"link {position}:{named(position, atom)} - "
                    f"{fragment_id}:{fragment_name}",
                )

    if unreadable:
        notes.append(
            f"{len(unreadable)} of {len(decomposition.residues)} residues could "
            f"not be read, so their atoms are the CCD's unknown residue and not "
            f"the ones given: positions {unreadable}"
        )

    aligned = _aligned(units, noncanonical)
    report = [
        f"chain {'+'.join(ids)}: {len(units)} positions "
        f"({len(decomposition.residues)} residues"
        + (f" and {len(units) - len(decomposition.residues)} cap"
           + ("s" if len(units) - len(decomposition.residues) > 1 else "")
           if len(units) > len(decomposition.residues) else "")
        + f") read from {decomposition.n_atoms} atoms"
        + (", cyclic" if protein.get("cyclic") else ""),
        f"sequence   {sequence}",
        f"MSA        {aligned}   (what the MSA is searched with)",
        "",
        # Column by column only when the two differ. For a peptide that is
        # entirely canonical amino acids they are the same string, and showing
        # it twice says nothing.
        *([*_columns(units, aligned), ""] if sequence != aligned else []),
        f"  {'pos':>4}  {'as written':<12} {'typed':<5} {'atoms':>5}  how it was named",
    ]
    report += [
        f"  {position:>4}  {written:<12} {typed:<5} {atoms:>5}  {why}"
        for position, (written, typed, atoms, why) in enumerate(table, start=1)
    ]
    if notes:
        report += ["", "notes:"]
        report += [f"  - {note}" for note in notes]
    return items, constraints, report


def expanded_name(name: str) -> str:
    """The file the reading of a peptide: entity is written to."""
    return f"{name}.peptide.yaml"


def expand_schema(
    schema: dict, name: str = "input", report_dir: Optional[Path] = None
) -> dict:
    """Rewrite every ``peptide:`` entity in a parsed input into known ones.

    How each one was read is written to ``report_dir`` as the expanded input
    with the reading above it in comments, so it can be checked, and corrected
    by running that file instead.
    """
    sequences = schema.get("sequences", [])
    if not any("peptide" in item for item in sequences):
        return schema

    taken: set[str] = set()
    for item in sequences:
        entity = next(iter(item.values()))
        ids = entity.get("id") if isinstance(entity, dict) else None
        if isinstance(ids, str):
            taken.add(ids)
        elif isinstance(ids, list):
            taken.update(str(i) for i in ids)

    rewritten: list[dict] = []
    constraints = list(schema.get("constraints", []))
    report: list[str] = []
    for item in sequences:
        if "peptide" not in item:
            rewritten.append(item)
            continue
        spec = dict(item["peptide"])
        threshold = spec.pop("match_threshold", None)
        items, new_constraints, lines = expand(
            spec, taken, None if threshold is None else float(threshold)
        )
        rewritten.extend(items)
        constraints.extend(new_constraints)
        report += lines + [""]
        for line in lines:
            logger.info("%s", line)
        protein = items[0]["protein"]
        click.echo(
            f"Read peptide {protein['id']} as {protein['sequence']}, aligned as "
            f"{_aligned_from(protein)}"
            + (f", plus {len(items) - 1} fragment(s) as ligands" if len(items) > 1 else "")
        )

    out = dict(schema)
    out["sequences"] = rewritten
    if constraints:
        out["constraints"] = constraints

    if report_dir is not None:
        try:
            report_dir.mkdir(parents=True, exist_ok=True)
            body = yaml.safe_dump(out, sort_keys=False, default_flow_style=False)
            path = report_dir / expanded_name(name)
            path.write_text(
                "\n".join(
                    [
                        f"# How a peptide: entity of {name} was read.",
                        "#",
                        *[f"# {line}".rstrip() for line in report],
                        "# Below is the input that was actually parsed. Nothing here",
                        "# is a peptide: entity any more, so this file can be edited",
                        "# and run directly to correct anything above.",
                        "",
                        body,
                    ]
                )
            )
            click.echo(f"Wrote how it was read to {path}")
        except OSError as exc:  # pragma: no cover - a report must not stop a run
            logger.warning("could not write the peptide report: %s", exc)
    return out


def _aligned_from(protein: dict) -> str:
    """The aligned sequence of an already-rewritten protein entity."""
    labels = protein.get("noncanonical") or {}
    units = nc.split_sequence(
        protein["sequence"],
        set(labels) | set(nc.BUILTIN_RESIDUES) | set(nc.BUILTIN_CAPS),
        bracket_only=set(nc.BUILTIN_CAPS) - set(labels),
    )
    return _aligned(units, labels)
