"""Decompose a peptide given as a single SMILES into residues.

A macrocycle, a stapled peptide or any peptidomimetic is often deposited and
handed around as one SMILES, with no sequence attached. This module reads the
peptide back out of it: it finds the backbone units, orders them along the
chain, works out which canonical amino acid each one is a version of, and says
which atoms belong to no residue at all.

What it is for: a ``peptide:`` input that behaves like a protein chain -- an MSA
searched on the inferred sequence, a trunk typed residue by residue -- while the
atoms stay the ones the SMILES describes, as for the single residues in
``noncanonical``. That wiring is deliberately not here yet. This module reports,
so the decomposition can be read and scored against known sequences before
anything is predicted from it.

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

from dataclasses import dataclass, field
from typing import Optional

from rdkit import Chem

from boltz.data.parse import noncanonical as nc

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
    is_dextro: bool
    n_substituted: bool


@dataclass
class Decomposition:
    """What one peptide SMILES turned out to be."""

    sequence: str
    residues: list[Residue]
    cyclic: bool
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
) -> tuple[list[int], bool, list[str]]:
    """Order units along the chain. Returns (order, cyclic, notes)."""
    notes: list[str] = []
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
    return order, cyclic, notes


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

    order, cyclic, order_notes = _order(mol, units)
    notes.extend(order_notes)
    owner = _claim_atoms(mol, units)

    residues: list[Residue] = []
    for position, unit_idx in enumerate(order, start=1):
        n, ca, c, o = units[unit_idx]
        atoms = {idx for idx, who in owner.items() if who == unit_idx}
        capped = _capped(mol, atoms, c)

        letter, token, basis, exact, dextro = "X", "X", "could not be capped", False, False
        frag_smiles = ""
        if capped is not None:
            frag_smiles = Chem.MolToSmiles(capped)
            try:
                backbone = nc.find_backbone(capped, f"residue {position}")
                letter, _, _, basis = nc.closest_amino_acid(capped, backbone)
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
            f"({sum(len(g) for g in components)} atoms); these are the bonded "
            f"ligands a peptide: entity would hand over separately"
        )

    return Decomposition(
        sequence="".join(r.letter for r in residues),
        residues=residues,
        cyclic=cyclic,
        ligands=components,
        ligand_smiles=ligand_smiles,
        notes=notes,
        n_atoms=mol.GetNumAtoms(),
    )
