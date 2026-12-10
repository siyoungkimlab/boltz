"""Non-canonical residues written as SMILES inside a polymer chain.

A residue the user spells ``X1``, ``X2``, ... in a protein sequence and defines
by SMILES: a post-translational modification, or a peptidomimetic unit, that has
no CCD code. The commonest of them have names already -- ``pS``, ``pT``, ``pY``
and the D-amino acids ``dA`` ... ``dY``, see :data:`BUILTIN_RESIDUES` -- and need
no SMILES written out. Boltz asks three things of an in-chain residue that a CCD component
gives for free, and this module supplies them:

* **Atoms named and ordered so the tokenizer finds the backbone frame.**
  ``tokenize/boltz2.py`` reads ``atoms[0]``, ``atoms[1]`` and ``atoms[2]`` as N,
  CA and C to build a protein frame, with a comment saying atoms are always in
  that order, so the backbone has to come first and in that order.
* **A ``leaving_atom`` property**, so ``parse_ccd_residue(drop_leaving_atoms=
  True)`` drops the backbone hydroxyl exactly as it drops a CCD's leaving atoms.
  Boltz's standard residues carry no OXT (see ``const.ref_atoms``), so the
  hydroxyl oxygen always goes, whether or not the residue is terminal.
* **A 3D reference conformer**, which is where ``ref_pos`` comes from.

It also picks the canonical amino acid the residue most resembles. That parent is
what the trunk and the MSA see -- it becomes the residue's ``type`` -- so a
phosphoserine is a serine to the alignment and an unnatural leucine analogue is a
leucine, instead of every one of them being UNK.

The parent is chosen from the **side chain alone**. Every amino acid shares the
same backbone, so comparing whole molecules washes the difference out: the
backbone would supply most of the similarity and the ranking would be dominated
by size. The side chain is cut out the same way on both sides -- the query and
each of the 20 canonicals go through this module's own ``find_backbone`` -- and
compared by Morgan-fingerprint Tanimoto, with the heavy-atom count as the
tie-break. ``parent:`` in the YAML overrides the choice.

Nothing here guesses silently. An unparseable SMILES, a missing or ambiguous
backbone, an unusable element and a failed embedding each raise, and the chosen
parent is logged with its score and the runners-up.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator

logger = logging.getLogger(__name__)

#: An alpha-amino-acid backbone, written as the free acid the way a CCD
#: component is: N-CA-C(=O)-OH. The nitrogen is any trivalent N that is not
#: double-bonded, so an N-methylated or proline-like ring nitrogen still
#: matches; CA is any sp3 carbon, so an alpha-substituted (Calpha-methyl)
#: residue matches too. The last oxygen is the one that leaves on forming the
#: peptide bond, as a neutral acid or a carboxylate.
BACKBONE_SMARTS = "[NX3;!$([NX3]=*)][CX4][CX3](=[OX1])[OX2,OX1-]"

#: The 20 canonical amino acids as free acids, in their L configuration. Only
#: the side chains are used for inference, cut out with ``find_backbone`` so the
#: query and the reference are treated identically -- but the configuration has
#: to be right regardless, because the D-amino acids of
#: :data:`BUILTIN_RESIDUES` are generated from these by mirroring, and a
#: mirrored D entry is an L residue.
#:
#: Written uniformly as ``N[C@@H](<side chain>)C(=O)O``, which is the L
#: configuration throughout. It is worth knowing why that is not the same as
#: "CA is S": CIP labels follow substituent priority, so L-cysteine is (R) while
#: every other L-amino acid is (S), its sulfur outranking the carboxyl. Hand-
#: written SMILES got this wrong here before -- entries spelled side-chain-first,
#: such as ``C[C@@H](N)C(=O)O`` for alanine, are the D form -- and nothing
#: noticed until the D-amino acids were generated and their alpha carbons came
#: out S. :func:`_check_canonical_configurations` is the guard that now does.
CANONICAL_AA: dict[str, str] = {
    "G": "NCC(=O)O",
    "A": "N[C@@H](C)C(=O)O",
    "V": "N[C@@H](C(C)C)C(=O)O",
    "L": "N[C@@H](CC(C)C)C(=O)O",
    "I": "N[C@@H]([C@@H](C)CC)C(=O)O",
    "P": "OC(=O)[C@@H]1CCCN1",
    "F": "N[C@@H](Cc1ccccc1)C(=O)O",
    "Y": "N[C@@H](Cc1ccc(O)cc1)C(=O)O",
    "W": "N[C@@H](Cc1c[nH]c2ccccc12)C(=O)O",
    "S": "N[C@@H](CO)C(=O)O",
    "T": "N[C@@H]([C@@H](C)O)C(=O)O",
    "C": "N[C@@H](CS)C(=O)O",
    "M": "N[C@@H](CCSC)C(=O)O",
    "N": "N[C@@H](CC(N)=O)C(=O)O",
    "Q": "N[C@@H](CCC(N)=O)C(=O)O",
    "D": "N[C@@H](CC(=O)O)C(=O)O",
    "E": "N[C@@H](CCC(=O)O)C(=O)O",
    "K": "N[C@@H](CCCCN)C(=O)O",
    "R": "N[C@@H](CCCNC(N)=N)C(=O)O",
    "H": "N[C@@H](Cc1c[nH]cn1)C(=O)O",
}

#: The CIP label expected at the alpha carbon of each L-amino acid. S for all
#: but cysteine, whose sulfur outranks the carboxyl; glycine has no centre.
#: Threonine and isoleucine carry a second centre as well, (3R) and (3S).
_EXPECTED_CA = {letter: "S" for letter in CANONICAL_AA}
_EXPECTED_CA["C"] = "R"
del _EXPECTED_CA["G"]
_EXPECTED_SECOND = {"T": "R", "I": "S"}


def _check_canonical_configurations() -> None:
    """Assert that every entry of :data:`CANONICAL_AA` really is the L form.

    Cheap, and it runs before anything can use the table, because the cost of
    the table being wrong is silent: the side-chain inference is topological and
    would not notice, while every generated D-amino acid would be an L residue
    wearing a D label, guided by a chiral constraint pointing the wrong way.
    """
    for letter, smiles in CANONICAL_AA.items():
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            msg = f"canonical amino acid {letter} does not parse: {smiles!r}"
            raise NonCanonicalError(msg)
        Chem.AssignStereochemistry(
            mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
        )
        centres = dict(Chem.FindMolChiralCenters(mol, includeUnassigned=False))
        ca = find_backbone(mol, f"canonical {letter}").ca
        want = _EXPECTED_CA.get(letter)
        if want is None:
            if centres:
                msg = f"canonical {letter} should have no stereocentre, has {centres}"
                raise NonCanonicalError(msg)
            continue
        if centres.get(ca) != want:
            msg = (
                f"canonical {letter} is not the L form: its alpha carbon is "
                f"{centres.get(ca)}, expected {want} ({smiles!r})"
            )
            raise NonCanonicalError(msg)
        second = _EXPECTED_SECOND.get(letter)
        if second is not None:
            others = [lab for idx, lab in centres.items() if idx != ca]
            if others != [second]:
                msg = (
                    f"canonical {letter} should have a second centre {second}, "
                    f"found {others} ({smiles!r})"
                )
                raise NonCanonicalError(msg)


#: Residues common enough to be worth a name, usable with no SMILES written
#: out: ``pS``, ``pT``, ``pY`` in a sequence, bracketed or not, alongside the
#: D-amino acids added below.
#:
#: The phosphate is written as the **dianion**, which is what a phosphomonoester
#: is at physiological pH: pKa2 is about 6.0-6.5 for phosphoserine and
#: phosphothreonine and about 5.7 for phosphotyrosine, so at 7.4 the -2 form
#: dominates and the neutral acid is a vanishing fraction. These are formal
#: charges on the oxygens, so they reach ``ParsedAtom.charge``, and from the
#: reference molecule they reach the model's own ``ref_charge`` atom feature,
#: which featurizerv2 reads off the molecule by atom name.
#:
#: The backbone is written neutral, as the free amino acid, because both of its
#: ends are consumed when the residue enters the chain: the hydroxyl leaves and
#: the nitrogen takes a peptide bond, so neither carries a terminal charge. The
#: molecule's net charge is therefore -2, the residue's own.
#:
#: Each states its parent rather than inferring it: a phosphoserine is a serine
#: to an alignment, and that is knowledge, not a measurement. Declaring the same
#: label under ``noncanonical`` overrides the entry, so a different protonation
#: state is one line away.
BUILTIN_RESIDUES: dict[str, dict[str, str]] = {
    "pS": {
        "smiles": "N[C@@H](COP(=O)([O-])[O-])C(=O)O",
        "parent": "S",
    },
    "pT": {
        "smiles": "C[C@@H](OP(=O)([O-])[O-])[C@@H](N)C(=O)O",
        "parent": "T",
    },
    "pY": {
        "smiles": "N[C@@H](Cc1ccc(OP(=O)([O-])[O-])cc1)C(=O)O",
        "parent": "Y",
    },
}


def _mirror_smiles(smiles: str) -> Optional[str]:
    """``smiles`` with every tetrahedral centre inverted, or None if it has none.

    A D-amino acid is the enantiomer of the L one, so every centre flips, not
    only the alpha carbon. That distinction is the whole point for the two
    residues with a second centre: D-threonine is (2R,3S) and D-isoleucine
    (2R,3S), the mirror images, whereas inverting CA alone would give
    D-allo-threonine and D-allo-isoleucine, different compounds. Glycine has no
    centre and no D form, and is the one canonical residue absent here.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:  # pragma: no cover - the table is ours
        return None
    flips = {
        Chem.ChiralType.CHI_TETRAHEDRAL_CW: Chem.ChiralType.CHI_TETRAHEDRAL_CCW,
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW: Chem.ChiralType.CHI_TETRAHEDRAL_CW,
    }
    flipped = 0
    for atom in mol.GetAtoms():
        new_tag = flips.get(atom.GetChiralTag())
        if new_tag is not None:
            atom.SetChiralTag(new_tag)
            flipped += 1
    return Chem.MolToSmiles(mol) if flipped else None


#: The D-amino acids, ``dA`` ... ``dY``, one per canonical residue that has a
#: stereocentre. Each is typed as its own letter, because chirality is not in
#: the one-letter alphabet and an alignment has nothing else to offer: a D-leucine
#: is a leucine to the MSA and to the trunk. What makes it D is the geometry,
#: and that is carried by the chiral constraint built from the molecule below --
#: so these residues depend on the CIP ranks assigned in :func:`build`, without
#: which ``compute_chiral_atom_constraints`` silently emits nothing and a D
#: residue would be guided as freely as an L one.
BUILTIN_RESIDUES.update(
    {
        f"d{letter}": {"smiles": mirrored, "parent": letter}
        for letter, smiles in CANONICAL_AA.items()
        if (mirrored := _mirror_smiles(smiles)) is not None
    }
)

#: Terminal caps, written in a sequence as ``[ACE]`` and ``[NME]``. These are
#: CCD components, not SMILES: the CCD has them, with the atom names and the
#: leaving-atom flags a cap needs, so there is nothing to infer and nothing to
#: build. The value is the CCD code the label resolves to.
#:
#: ``NHE`` is here as an alias because Amber and boonza both call the amide cap
#: that, while the CCD's NHE is an unrelated sulfonamide of thirty atoms and the
#: cap is ``NH2``. Taking the name at face value would quietly put the wrong
#: molecule on the end of the chain.
#:
#: Caps are **bracketed only**. ``ACE`` and ``NME`` are three perfectly good
#: amino acids spelled in a row, so reading them inline would turn
#: Ala-Cys-Glu into an acetyl group in any sequence that happened to contain
#: it. :data:`BUILTIN_RESIDUES` is matched inline because ``pS`` and ``dL``
#: cannot be mistaken for residues, a lower-case letter being no amino acid.
BUILTIN_CAPS: dict[str, str] = {
    "ACE": "ACE",   # acetyl, on the N terminus
    "FOR": "FOR",   # formyl, on the N terminus
    "NME": "NME",   # N-methylamide, on the C terminus
    "NH2": "NH2",   # amide, on the C terminus
    "NHE": "NH2",   # what Amber and boonza call NH2
}

#: The CCD codes caps resolve to, which a sequence carries as residue names.
CAP_CODES: frozenset = frozenset(BUILTIN_CAPS.values())

#: A label in a sequence: ``X1`` as the user writes it, or ``[X1]`` when the
#: name needs delimiting. Plain single letters are everything else.
_UNIT_RE = re.compile(r"\[([A-Za-z][A-Za-z0-9_]*)\]|([A-Za-z][0-9]+)|([A-Za-z])")

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

#: Containment is only evidence if the match respects rings. A plain molecule
#: used as a substructure query matches far too loosely for this purpose: an
#: aliphatic query carbon matches an aromatic one, so leucine's side chain
#: embeds into a benzene ring and 3-cyclohexylalanine comes out an isoleucine.
#: adjustRingChain adds a ring/chain constraint to every query atom, so an
#: acyclic side chain can no longer be found inside a ring.
_RING_AWARE = Chem.AdjustQueryParameters.NoAdjustments()
_RING_AWARE.adjustRingChain = True

#: A canonical side chain this small is contained in every residue that has one
#: -- alanine's is a single carbon -- so its containment says nothing, and left
#: in it wins every comparison by default: 3-pyridylalanine came out an alanine
#: while phenylalanine sat at 0.48 similarity, unused.
MIN_CONTAINMENT_ATOMS = 2

#: Below this similarity, with nothing contained, the ranking is thin evidence:
#: 3-cyclohexylalanine, a pure hydrocarbon, comes out an aspartate at 0.20 with
#: isoleucine fourth. A parent is still named -- every residue gets one, because
#: it is a hint for the alignment and the trunk rather than a correctness gate,
#: and the nearest canonical is more use than no residue at all -- but it is
#: logged as a warning naming the runners-up, because it is the kind of choice
#: worth overriding with parent:. Residues that really do resemble a canonical
#: clear this easily: the pyridylalanines sit at 0.38-0.50.
MIN_SIMILARITY = 0.3


def _ring_aware_query(frag: Chem.Mol) -> Chem.Mol:
    """``frag`` as a substructure query that cannot cross the ring/chain line."""
    try:
        return Chem.AdjustQueryProperties(frag, _RING_AWARE)
    except Exception:  # noqa: BLE001 - older RDKit; loose matching is the cost
        return frag


class NonCanonicalError(ValueError):
    """A non-canonical residue specification that cannot be used."""


#: How a non-canonical residue is tokenized. Set from --noncanonical-tokens,
#: through the environment because the tokenizer runs in the dataloader's
#: worker processes, as LIGAND_FF_PYTHON and LIGAND_FF_CHARGE_MODEL are.
TOKENS_ENV = "BOLTZ_NONCANONICAL_TOKENS"

#: "residue": one token for the whole residue, typed as its parent amino acid,
#: so the trunk sees a residue and the atoms are grouped under it. This is what
#: Boltz-2 already does for a CCD modification, and it is the closer of the two
#: to what the model was trained on.
#:
#: "atom": one token per atom, each typed as the parent, so the residue's atoms
#: are ungrouped and get their own pair representation. This is what Boltz-1
#: already does for any non-standard residue. It is the more expressive choice
#: and the further from training: no checkpoint has seen atom-level tokens
#: carrying a real amino-acid type.
#:
#: Neither is obviously right, which is why both are reachable. "residue" is
#: the default on both models, so the same input is tokenized the same way
#: whichever one runs it.
#:
#: This governs only a residue that carries a parent, which is to say one given
#: as SMILES through this module. A CCD modification keeps whatever its model
#: always did with it -- residue-level on Boltz-2, per atom on Boltz-1 --
#: because those inputs predate the flag and each checkpoint saw them that way;
#: changing them under an existing input is not this flag's business.
TOKEN_MODES = ("residue", "atom")

#: What the inferred parent is allowed to decide. Set from --noncanonical-parent.
PARENT_ENV = "BOLTZ_NONCANONICAL_PARENT"

#: The parent does two separable jobs: it picks the MSA column the residue is
#: aligned against, and it types the residue's token.
#:
#: "msa" (the default) gives it only the alignment. The token stays the unknown
#: residue, which is what this model is given for a CCD modification and so the
#: only typing any checkpoint has seen for a residue that is not standard. The
#: parent still decides the sequence that is searched and aligned, which is what
#: it is for.
#:
#: "type" gives it both, so the trunk sees a leucine where an N-methyl-leucine
#: is. That looks like more information and measured as less: on six PRETZEL
#: peptides it cost 8.95 A against 1.47 on cyclosporin A, 7.98 against 1.46 on
#: an analogue of it, and 5.43 against 1.34 on 8CIX_B, best of five samples,
#: pocket-aligned, everything else equal. The reason is visible in the parse
#: log: those residues are N-methylated, nothing canonical resembles them, and
#: each was typed on a side-chain similarity of 0.23 to 0.25. A confident wrong
#: answer is worse to the trunk than no answer, and the ligand arm -- one
#: molecule, no residues at all -- beat "type" on the same targets.
#:
#: So "type" is for a parent that is a fact rather than a guess: a phosphoserine
#: is a serine, and a D-leucine is a leucine. The log gives the similarity each
#: was chosen on, which is how to tell the two cases apart.
PARENT_MODES = ("msa", "type")


def parent_mode(default: str = "msa") -> str:
    """What the parent decides, or ``default`` when the flag is unset."""
    value = os.environ.get(PARENT_ENV, "").strip().lower()
    if not value:
        return default
    if value not in PARENT_MODES:
        msg = (
            f"{PARENT_ENV}={value!r}: expected one of {', '.join(PARENT_MODES)}"
        )
        raise NonCanonicalError(msg)
    return value


def token_mode(default: str) -> str:
    """The tokenization asked for, or ``default`` when the flag is unset."""
    value = os.environ.get(TOKENS_ENV, "").strip().lower()
    if not value:
        return default
    if value not in TOKEN_MODES:
        msg = (
            f"{TOKENS_ENV}={value!r}: expected one of {', '.join(TOKEN_MODES)}"
        )
        raise NonCanonicalError(msg)
    return value


@dataclass
class NonCanonicalResidue:
    """One resolved ``X1``: the molecule, and the parent it is typed as."""

    label: str
    smiles: str
    mol: Chem.Mol
    parent_letter: str
    #: The letter this residue contributes to the sequence that is searched and
    #: aligned. The parent, unless ``align_as`` beside the smiles says
    #: otherwise -- ``align_as: X`` to put nothing in the query for a residue
    #: whose parent is not to be trusted.
    align_letter: str
    #: Name of the first side-chain atom, used as the token's distogram atom
    #: the way a standard residue uses CB. None for a glycine-like residue.
    cb_name: Optional[str]
    score: Optional[float]
    ranking: list[tuple[str, float]]
    explicit_parent: bool


@dataclass
class Backbone:
    """Atom indices of a matched backbone."""

    n: int
    ca: int
    c: int
    o: int
    #: The hydroxyl / carboxylate oxygen, which leaves on forming the bond.
    ox: int


def find_backbone(mol: Chem.Mol, what: str = "residue") -> Backbone:
    """The one alpha-amino-acid backbone in ``mol``.

    Raises when there is none -- the residue cannot sit in a chain without one
    -- or more than one, where which unit is the residue is the user's call to
    make, not ours to guess.
    """
    pattern = Chem.MolFromSmarts(BACKBONE_SMARTS)
    matches = mol.GetSubstructMatches(pattern, uniquify=True)
    if not matches:
        msg = (
            f"{what}: no alpha-amino-acid backbone found. Write it as the free "
            f"amino acid, N-CA-C(=O)-OH, the way a CCD component is written: "
            f"the hydroxyl is dropped when the residue goes into the chain. "
            f"SMILES was {Chem.MolToSmiles(mol)!r}"
        )
        raise NonCanonicalError(msg)
    if len(matches) > 1:
        found = ", ".join(str(m) for m in matches[:4])
        msg = (
            f"{what}: {len(matches)} alpha-amino-acid backbones found (atom "
            f"tuples {found}). This looks like more than one residue; give one "
            f"residue per label, or split it across several labels."
        )
        raise NonCanonicalError(msg)
    # A dipeptide has only one free acid, so the match above does not catch
    # it; count amino-acid units, amide-bonded ones included. Taking the
    # C-terminal unit's backbone would attach the chain through an atom in the
    # middle of the residue.
    units = mol.GetSubstructMatches(
        Chem.MolFromSmarts("[NX3;!$([NX3]=*)][CX4][CX3]=[OX1]"), uniquify=True
    )
    if len(units) > 1:
        msg = (
            f"{what}: {len(units)} amino-acid units found, so this is a peptide "
            f"rather than one residue. Give one residue per label."
        )
        raise NonCanonicalError(msg)

    n, ca, c, o, ox = matches[0]
    return Backbone(n=n, ca=ca, c=c, o=o, ox=ox)


def _side_chain(
    mol: Chem.Mol, bb: Backbone
) -> tuple[Optional[Chem.Mol], int, bool, str]:
    """The side chain as a molecule of its own, its heavy-atom count, and
    whether it closes a ring onto the backbone nitrogen (proline-like).

    Collected by walking out from CA without crossing the backbone, then handed
    to ``MolFragmentToSmiles`` and reparsed. Deleting atoms from an ``RWMol``
    instead leaves a molecule with no ring information and broken valences,
    which makes any fingerprint of it meaningless -- and makes the Morgan
    generator abort with "RingInfo not initialized". CA is kept, so how the
    attachment is substituted is part of the comparison.
    """
    backbone = {bb.n, bb.c, bb.o, bb.ox}
    keep = {bb.ca}
    stack = [
        neighbour.GetIdx()
        for neighbour in mol.GetAtomWithIdx(bb.ca).GetNeighbors()
        if neighbour.GetIdx() not in backbone and neighbour.GetAtomicNum() != 1
    ]
    ring_to_n = False
    while stack:
        idx = stack.pop()
        if idx in keep:
            continue
        keep.add(idx)
        for neighbour in mol.GetAtomWithIdx(idx).GetNeighbors():
            nidx = neighbour.GetIdx()
            if nidx == bb.n:
                ring_to_n = True
            if nidx in backbone or neighbour.GetAtomicNum() == 1:
                continue
            if nidx not in keep:
                stack.append(nidx)

    heavy = len(keep) - 1  # CA is the attachment, not side chain
    if heavy <= 0:
        return None, 0, False, ""

    smiles = Chem.MolFragmentToSmiles(mol, atomsToUse=sorted(keep), canonical=True)
    frag = Chem.MolFromSmiles(smiles)
    if frag is None:
        frag = Chem.MolFromSmiles(smiles, sanitize=False)
        if frag is not None:
            Chem.SanitizeMol(frag, catchErrors=True)

    # The side chain again, canonicalized, with CA as a dummy atom: an identity
    # to compare exactly. Both ends of this matter. CA has to be present,
    # because dropping it loses where the chain attaches and makes a propyl
    # indistinguishable from an isopropyl -- norvaline would read as a valine
    # and tert-leucine as a leucine, each at a spurious 1.00. But CA must not be
    # an ordinary carbon either, because then leucine's side chain and
    # isoleucine's are the same five-carbon tree, every score ties between them,
    # and leucine comes out an ISOLEUCINE. As a dummy it anchors the attachment
    # without being part of the chain: isobutyl and sec-butyl, told apart.
    anchored = Chem.RWMol(mol)
    anchored.GetAtomWithIdx(bb.ca).SetAtomicNum(0)
    identity = Chem.MolFragmentToSmiles(
        anchored.GetMol(), atomsToUse=sorted(keep), canonical=True
    )
    return frag, heavy, ring_to_n, identity


_CANONICAL_CACHE: Optional[dict] = None


def _canonical_side_chains() -> dict:
    """{letter: (fragment, heavy atoms, proline-like, fingerprint)}.

    Glycine is absent: it has no side chain, and it is the answer only when the
    query has none either, which is settled before any comparison.
    """
    global _CANONICAL_CACHE  # noqa: PLW0603
    if _CANONICAL_CACHE is None:
        cache = {}
        for letter, smiles in CANONICAL_AA.items():
            ref = Chem.MolFromSmiles(smiles)
            if ref is None:  # pragma: no cover - the table is ours
                msg = f"canonical amino acid {letter} failed to parse"
                raise NonCanonicalError(msg)
            frag, heavy, ring_to_n, identity = _side_chain(
                ref, find_backbone(ref, f"canonical {letter}")
            )
            if frag is None:  # glycine
                continue
            cache[letter] = (
                _ring_aware_query(frag),
                heavy,
                ring_to_n,
                _MORGAN.GetFingerprint(frag),
                identity,
            )
        _CANONICAL_CACHE = cache
    return _CANONICAL_CACHE


def _heteroatoms(frag: Chem.Mol) -> frozenset:
    """The non-carbon elements in a side chain, hydrogens aside."""
    return frozenset(
        atom.GetSymbol()
        for atom in frag.GetAtoms()
        if atom.GetAtomicNum() not in (1, 6)
    )


def closest_amino_acid(
    mol: Chem.Mol, bb: Backbone
) -> tuple[str, Optional[float], list[tuple[str, float]], str]:
    """The canonical amino acid this residue is a version of.

    Containment first, fingerprint similarity second, because of what these
    residues actually are: nearly always a canonical residue with something
    added -- a phosphate on serine, an acetyl or a methyl on lysine, a methyl on
    the alpha carbon. For those the canonical side chain is a *substructure* of
    the query's, which is an exact fact rather than a score, so the answer is
    the largest canonical side chain the query contains. Similarity alone gets
    this wrong: small side chains all score about 0.25 against each other, and
    phosphoserine comes out an aspartate.

    Containment is deliberately narrow, because a loose reading of it is worse
    than none: it has to respect rings (see ``_RING_AWARE``) and it ignores side
    chains of fewer than ``MIN_CONTAINMENT_ATOMS`` atoms, since alanine's single
    carbon sits inside every side chain there is. A ring-swapped residue -- a
    pyridine where a canonical has a benzene -- is contained in nothing, and is
    settled on similarity instead, which puts 3-pyridylalanine at phenylalanine
    where containment alone put it at alanine.

    Proline competes only when the query also closes a ring onto the backbone
    nitrogen. Its side chain is otherwise a bare propyl, which would swallow
    every unbranched aliphatic residue.

    Every residue gets a parent. One chosen on thin evidence is warned about
    rather than refused: see ``MIN_SIMILARITY``.

    Returns (letter, tanimoto, ranking, basis).
    """
    frag, heavy, ring_to_n, identity = _side_chain(mol, bb)
    if frag is None:
        return "G", None, [], "no side chain"

    query_fp = _MORGAN.GetFingerprint(frag)

    # A side chain of nothing but carbon is typed as a residue whose side chain
    # is nothing but carbon. Morgan similarity on a short aliphatic fragment is
    # close to meaningless -- it made norvaline a CYSTEINE and
    # 3-cyclohexylalanine an ASPARTATE, both ahead of leucine and isoleucine --
    # and of all the ways to be wrong, handing a hydrocarbon a polar or charged
    # parent is the one that most misleads the alignment. The rule runs one way
    # only: a side chain that does carry a heteroatom is compared against
    # everything, because a pyridine ring belongs with phenylalanine and would
    # be lost if nitrogen had to match nitrogen.
    hydrocarbon = not _heteroatoms(frag)

    # Exact first: a side chain that is a canonical side chain belongs to that
    # residue, and no score should be consulted. Without this an unmodified
    # residue written as SMILES is not guaranteed to map to itself.
    for letter, entry in _canonical_side_chains().items():
        if entry[4] == identity and entry[2] == ring_to_n:
            return letter, 1.0, [(letter, 1.0)], "its side chain is " + letter + "'s"

    scored = []
    for letter, (ref_frag, ref_heavy, ref_ring, ref_fp, _) in (
        _canonical_side_chains().items()
    ):
        if ref_ring != ring_to_n:
            continue
        if hydrocarbon and _heteroatoms(ref_frag):
            continue
        contained = ref_heavy >= MIN_CONTAINMENT_ATOMS and bool(
            frag.GetSubstructMatch(ref_frag)
        )
        tanimoto = DataStructs.TanimotoSimilarity(query_fp, ref_fp)
        scored.append((letter, contained, ref_heavy, tanimoto, abs(heavy - ref_heavy)))

    if not scored:  # a proline-like query with proline somehow absent
        return "G", None, [], "no comparable canonical residue"

    # Contained before not contained; among the contained the largest, which is
    # the most specific; otherwise similarity, then the closest size.
    scored.sort(
        key=lambda row: (
            not row[1],
            -row[2] if row[1] else 0,
            -row[3],
            row[4],
            row[0],
        )
    )
    ranking = [(letter, round(t, 3)) for letter, _, _, t, _ in scored]
    best = scored[0]
    if not best[1] and best[3] < MIN_SIMILARITY:
        shown = ", ".join(f"{letter} {value:.2f}" for letter, value in ranking[:3])
        logger.warning(
            "this residue resembles no canonical side chain closely: taking %s "
            "on a similarity of only %.2f (%s). That parent types the residue "
            "and picks the MSA column the chain is aligned against, so set "
            "'parent:' beside the smiles if another residue plays its role "
            "better.",
            best[0],
            best[3],
            shown,
        )
    basis = (
        f"its side chain contains {best[0]}'s"
        if best[1]
        else "side-chain fingerprint similarity"
    )
    return best[0], best[3], ranking, basis


def _assign_names(
    mol: Chem.Mol, bb: Backbone, keep_ox: bool = False
) -> tuple[list[int], Optional[str]]:
    """Name every atom and return the atom order, plus the first side-chain name.

    The backbone takes its PDB names, N CA C O, and the hydroxyl takes OXT so a
    reader can see why it was dropped. Everything else is named by element and a
    running number in canonical rank order: deterministic, unique, within the 4
    characters ``convert_atom_name`` can pack, and -- unlike guessing CB, CG,
    CD1 -- correct for a side chain with no canonical topology to name after.
    """
    names: dict[int, str] = {
        bb.n: "N",
        bb.ca: "CA",
        bb.c: "C",
        bb.o: "O",
        bb.ox: "OXT",
    }
    used = set(names.values())

    canonical_order = list(Chem.CanonicalRankAtoms(mol))
    rest = [i for i in range(mol.GetNumAtoms()) if i not in names]
    rest.sort(key=lambda i: canonical_order[i])

    counts: dict[str, int] = {}
    for idx in rest:
        symbol = mol.GetAtomWithIdx(idx).GetSymbol().upper()
        while True:
            counts[symbol] = counts.get(symbol, 0) + 1
            candidate = f"{symbol}{counts[symbol]}"
            if candidate not in used:
                break
        if len(candidate) > 4:
            msg = (
                f"atom name {candidate!r} is longer than 4 characters; the "
                f"residue has too many atoms of one element to name"
            )
            raise NonCanonicalError(msg)
        names[idx] = candidate
        used.add(candidate)

    for idx, name in names.items():
        atom = mol.GetAtomWithIdx(idx)
        atom.SetProp("name", name)
        # parse_ccd_residue reads this on every atom it keeps.
        leaving = idx == bb.ox and not keep_ox
        atom.SetProp("leaving_atom", "1" if leaving else "0")

    # The backbone first and in order, because the tokenizer reads atoms 0, 1
    # and 2 as N, CA and C. OXT follows them: it is dropped on parsing, so it
    # must not sit between the backbone and the side chain... it does not,
    # being fourth, and dropping it leaves N, CA, C, O, side chain.
    heavy_rest = [i for i in rest if mol.GetAtomWithIdx(i).GetAtomicNum() != 1]
    hydrogens = [i for i in rest if mol.GetAtomWithIdx(i).GetAtomicNum() == 1]
    order = [bb.n, bb.ca, bb.c, bb.o, bb.ox, *heavy_rest, *hydrogens]

    # The side-chain atom bonded to CA, for the distogram atom. A standard
    # residue uses CB; a residue whose side chain is only hydrogens has none.
    cb_name = None
    for neighbour in mol.GetAtomWithIdx(bb.ca).GetNeighbors():
        idx = neighbour.GetIdx()
        if idx in (bb.n, bb.c) or neighbour.GetAtomicNum() == 1:
            continue
        cb_name = names[idx]
        break

    return order, cb_name


def build(label: str, spec: dict | str) -> NonCanonicalResidue:
    """Resolve one label's specification into a residue ready for parsing.

    ``spec`` is the SMILES, or a mapping with ``smiles`` and an optional
    ``parent`` (a one-letter code) that overrides the inferred parent.
    """
    if isinstance(spec, str):
        spec = {"smiles": spec}
    if "smiles" not in spec:
        msg = f"{label}: needs a 'smiles' entry, got keys {sorted(spec)}"
        raise NonCanonicalError(msg)

    smiles = str(spec["smiles"])
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        msg = f"{label}: RDKit cannot parse the SMILES {smiles!r}"
        raise NonCanonicalError(msg)

    bb = find_backbone(mol, label)

    explicit = spec.get("parent")
    if explicit is not None:
        parent = str(explicit).upper()
        if parent not in CANONICAL_AA:
            msg = (
                f"{label}: parent {explicit!r} is not a one-letter canonical "
                f"amino acid code ({''.join(sorted(CANONICAL_AA))})"
            )
            raise NonCanonicalError(msg)
        score, ranking, basis = None, [], "given"
    else:
        parent, score, ranking, basis = closest_amino_acid(mol, bb)

    # Hydrogens before embedding: ETKDG places them, and parse_ccd_residue
    # skips them when it reads the atoms, so keeping them costs nothing.
    mol = AllChem.AddHs(mol)
    bb = find_backbone(mol, label)
    # The hydroxyl is what leaves when a residue enters a chain, so it is
    # flagged and dropped -- except at the end of the chain, where it does not
    # leave and is an atom of the molecule like any other. Without keep_ox the
    # last residue comes out one oxygen short of what the SMILES describes,
    # which is a real atom of the deposited peptide quietly gone.
    keep_ox = bool(spec.get("keep_ox"))
    order, cb_name = _assign_names(mol, bb, keep_ox=keep_ox)
    mol = Chem.RenumberAtoms(mol, order)

    # Stereochemistry, with a _CIPRank on every atom.
    # compute_chiral_atom_constraints refuses to look at a molecule unless
    # *every* atom carries that property -- flagPossibleStereoCenters is what
    # makes RDKit rank atoms that are not stereogenic as well -- and it refuses
    # silently, returning no constraints. Without this the chiral potential has
    # nothing to hold, which costs an L residue little and makes a D residue
    # meaningless: it would be typed as its L parent and guided towards
    # whatever geometry the model prefers, which is the L one.
    Chem.AssignStereochemistry(
        mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
    )

    # Lazily imported: schema imports this module, so importing it at the top
    # would close the circle.
    from boltz.data.parse.schema import compute_3d_conformer

    if not compute_3d_conformer(mol):
        msg = f"{label}: failed to embed a 3D conformer for {smiles!r}"
        raise NonCanonicalError(msg)

    # The embedding is what the constraint's reference geometry comes from, so
    # the ranks are reasserted over the molecule that actually carries
    # coordinates.
    Chem.AssignStereochemistry(
        mol, cleanIt=True, force=True, flagPossibleStereoCenters=True
    )
    if not all(atom.HasProp("_CIPRank") for atom in mol.GetAtoms()):
        msg = (
            f"{label}: RDKit would not rank every atom of {smiles!r}, so no "
            f"chiral constraint can be built for it and its stereochemistry "
            f"would go unguided"
        )
        raise NonCanonicalError(msg)

    # The parent aligns as itself unless told otherwise. Aligning a thin
    # parent as X instead was tried and is not better: on the six PRETZEL
    # peptides it cost 1.63 A against 1.47 (median, best of five), and nothing
    # anywhere. A letter chosen on a 0.23 similarity is still worth more to a
    # search than no letter, so the choice is left to whoever writes the input.
    align_as = spec.get("align_as")
    align_letter = str(align_as).upper() if align_as is not None else parent

    if explicit is not None:
        logger.info("%s: parent %s (given)", label, parent)
    else:
        runners = ", ".join(f"{letter} {value:.2f}" for letter, value in ranking[1:4])
        logger.info(
            "%s: parent %s, because %s (next by similarity: %s)",
            label,
            parent,
            basis,
            runners or "none",
        )

    return NonCanonicalResidue(
        label=label,
        smiles=smiles,
        mol=mol,
        parent_letter=parent,
        align_letter=align_letter,
        cb_name=cb_name,
        score=score,
        ranking=ranking,
        explicit_parent=explicit is not None,
    )


def split_sequence(
    raw_sequence: str, labels: set[str], bracket_only: set[str] | None = None
) -> list[str]:
    """Split a sequence into one unit per residue.

    A unit is a single letter, or one of ``labels`` written as ``X1`` or
    ``[X1]``. Both spellings are accepted so that a sequence reads the way the
    user wrote it either way -- except for ``bracket_only`` names, which are
    read only in brackets because they would otherwise swallow ordinary
    residues: see :data:`BUILTIN_CAPS`.
    """
    # Longest first, so a label that starts with another label still reads as
    # itself. Matched case-sensitively and before anything else: this is what
    # lets pS, pT and pY be written inline, where the general label form
    # (a letter then digits) would read them as two residues. A lower-case
    # letter is never an amino acid, so there is nothing for them to collide
    # with -- "pS" cannot be read as proline then serine.
    known = sorted(labels - (bracket_only or set()), key=len, reverse=True)

    units: list[str] = []
    position = 0
    while position < len(raw_sequence):
        char = raw_sequence[position]
        if char.isspace():
            position += 1
            continue
        literal = next(
            (lab for lab in known if raw_sequence.startswith(lab, position)), None
        )
        if literal is not None:
            units.append(literal)
            position += len(literal)
            continue
        match = _UNIT_RE.match(raw_sequence, position)
        if match is None:
            msg = (
                f"cannot read position {position + 1} of the sequence "
                f"({raw_sequence[position:position + 8]!r})"
            )
            raise NonCanonicalError(msg)
        bracketed, labelled, letter = match.groups()
        if bracketed is not None:
            if bracketed not in labels:
                msg = (
                    f"[{bracketed}] is in the sequence but not defined under "
                    f"'noncanonical' (defined: {sorted(labels) or 'none'})"
                )
                raise NonCanonicalError(msg)
            units.append(bracketed)
        elif labelled is not None:
            if labelled not in labels:
                msg = (
                    f"{labelled} is in the sequence but not defined under "
                    f"'noncanonical' (defined: {sorted(labels) or 'none'}). "
                    f"A letter followed by digits is read as a label."
                )
                raise NonCanonicalError(msg)
            units.append(labelled)
        else:
            units.append(letter)
        position = match.end()
    return units


def mentions_label(raw_sequence: str) -> bool:
    """Whether a sequence needs resolving at all.

    A sequence using only ``pS``, ``pT``, ``pY`` or a bracketed name carries no
    ``noncanonical`` block to announce itself, so the parser has to notice it
    here. Everything else takes the plain character-by-character path it always
    did, which is what keeps ordinary sequences untouched.
    """
    return "[" in raw_sequence or any(
        label in raw_sequence for label in BUILTIN_RESIDUES
    )  # caps are bracketed, so the first test finds them


def resolve(
    raw_sequence: str, spec: dict | list, token_map: dict[str, str]
) -> tuple[list[str], dict[str, NonCanonicalResidue], str]:
    """Read a protein entity's ``noncanonical`` block.

    Three spellings are accepted, and all three end up as the same thing:

    1. inline labels, ``sequence: THISIX1SEQ`` with ``noncanonical: {X1: ...}``
    2. bracketed labels, ``sequence: THISI[X1]SEQ``, and the built-in names of
       :data:`BUILTIN_RESIDUES` either way: ``sequence: THISIpYSEQ`` needs no
       ``noncanonical`` block at all. Terminal caps are bracketed names too:
       ``sequence: [ACE]THISSEQ[NME]``, see :data:`BUILTIN_CAPS`
    3. positions, ``noncanonical: [{position: 6, smiles: ...}]``, which needs no
       label in the sequence at all and replaces whatever letter is there

    Returns (units, residues, msa_sequence): one unit per residue, the resolved
    residues by label, and the sequence to align and to hand the trunk, in which
    every label is its parent's one-letter code. That substitution is the point
    of the parent: the MSA is searched, and the residue typed, as the canonical
    amino acid, while the atoms stay the ones the SMILES describes.
    """
    positional: list[dict] = []
    labelled: dict[str, dict | str] = {}

    if isinstance(spec, dict):
        for key, value in spec.items():
            labelled[str(key)] = value
    elif isinstance(spec, list):
        for entry in spec:
            if not isinstance(entry, dict):
                msg = f"'noncanonical' list entries must be mappings, got {entry!r}"
                raise NonCanonicalError(msg)
            if "position" in entry:
                positional.append(entry)
            elif "label" in entry:
                labelled[str(entry["label"])] = entry
            else:
                msg = (
                    f"'noncanonical' entry needs 'position' or 'label': {entry!r}"
                )
                raise NonCanonicalError(msg)
    else:
        msg = f"'noncanonical' must be a mapping or a list, got {type(spec).__name__}"
        raise NonCanonicalError(msg)

    for label in labelled:
        if len(label) == 1 and label.upper() in token_map:
            msg = (
                f"{label!r} cannot be a label: a single letter that is an amino "
                f"acid code would shadow that residue everywhere in the "
                f"sequence. Use a longer name, such as {label}1."
            )
            raise NonCanonicalError(msg)

    residues = {label: build(label, value) for label, value in labelled.items()}

    # A built-in label is resolved only where the sequence uses one, and a
    # declared label of the same name wins: overriding pY with another
    # protonation state is one entry under 'noncanonical'.
    units = split_sequence(
        raw_sequence,
        set(residues) | set(BUILTIN_RESIDUES) | set(BUILTIN_CAPS),
        bracket_only=set(BUILTIN_CAPS) - set(residues),
    )
    for unit in units:
        if unit in residues or unit not in BUILTIN_RESIDUES:
            continue
        residues[unit] = build(unit, dict(BUILTIN_RESIDUES[unit]))

    # A cap becomes its CCD code, which parse_polymer loads the way it loads
    # any name that is not a standard residue. Nothing is built for it here:
    # the component carries its own atoms, names and leaving-atom flags.
    units = [BUILTIN_CAPS.get(u, u) if u not in residues else u for u in units]

    # Positional entries replace the residue at that position. They are applied
    # after the split so that a position counts residues, as the user sees them,
    # and not characters of a sequence that may hold multi-character labels.
    for entry in positional:
        index = int(entry["position"]) - 1
        if not 0 <= index < len(units):
            msg = (
                f"'noncanonical' position {entry['position']} is outside the "
                f"sequence, which has {len(units)} residues"
            )
            raise NonCanonicalError(msg)
        label = str(entry.get("label") or f"X{index + 1}")
        if label in residues:
            msg = f"{label}: defined twice"
            raise NonCanonicalError(msg)
        residues[label] = build(label, entry)
        units[index] = label

    # A cap is X to the alignment: it occupies a residue position, as it does in
    # the structure, and has no amino acid to be aligned as.
    msa_sequence = "".join(
        residues[unit].align_letter
        if unit in residues
        else "X"
        if unit in CAP_CODES
        else unit
        for unit in units
    )
    unknown = {
        u for u in units
        if u not in residues and u not in CAP_CODES and u not in token_map
    }
    if unknown:
        logger.warning(
            "sequence holds letters that are not amino acids and not labels: %s",
            ", ".join(sorted(unknown)),
        )
    return units, residues, msa_sequence


# Checked once, at import, rather than where the table is written: the guard
# needs find_backbone, which is defined below it. A wrong table raises here,
# before anything can be parsed with it.
_check_canonical_configurations()
