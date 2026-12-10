# Prediction

Once `boltz` is installed, you can run predictions with:

`boltz predict <INPUT_PATH> [OPTIONS]`

* `<INPUT_PATH>` can be either a single .yaml or .fasta file (YAML is preferred; FASTA is deprecated), or a directory, in which case predictions will be run on all `.yaml` and `.fasta` files inside.
* If you include `--use_msa_server`, the MSA will be generated automatically via the mmseqs2 server. Without this flag, you must provide a pre-computed MSA.
* If you include `--use_potentials`, Boltz will apply inference-time potentials to improve the physical plausibility of the predicted poses.
* Without the `--override` options, Boltz will try to use the cached preprocessed files and existing predictions, if any are present in your output directory (name of your input by default). Add the `--override` flag to run the prediction from scratch, e.g. if you change some parameters or complex details without changing the output directory. A prediction counts as existing only once it has every sample's confidence and the timing written after them, so one cut short, by a wall clock limit say, is predicted again rather than skipped for having left a folder behind.


## Input format

Boltz takes inputs in `.yaml` format, which specifies the components of the complex.  
Below is the full schema (each section is described in detail afterward):

```yaml
sequences:
    - ENTITY_TYPE:
        id: CHAIN_ID 
        sequence: SEQUENCE      # only for protein, dna, rna
        smiles: 'SMILES'        # only for ligand and peptide, exclusive with ccd
        ccd: CCD                # only for ligand, exclusive with smiles
        msa: MSA_PATH           # only for protein and peptide
        modifications:
          - position: RES_IDX   # index of residue, starting from 1
            ccd: CCD            # CCD code of the modified residue
        noncanonical:           # only for protein: residues given as SMILES
          LABEL: 'SMILES'       # the label is written in the sequence
        match_threshold: 0.5    # only for peptide
        cyclic: false
    - ENTITY_TYPE:
        id: [CHAIN_ID, CHAIN_ID]    # multiple ids in case of multiple identical entities
        ...
constraints:
    - bond:
        atom1: [CHAIN_ID, RES_IDX, ATOM_NAME]
        atom2: [CHAIN_ID, RES_IDX, ATOM_NAME]
    - pocket:
        binder: CHAIN_ID
        contacts: [[CHAIN_ID, RES_IDX/ATOM_NAME], [CHAIN_ID, RES_IDX/ATOM_NAME]]
        max_distance: DIST_ANGSTROM
        force: false # if force is set to true (default is false), a potential will be used to enforce the pocket constraint
    - contact:
        token1: [CHAIN_ID, RES_IDX/ATOM_NAME]
        token2: [CHAIN_ID, RES_IDX/ATOM_NAME]
        max_distance: DIST_ANGSTROM
        force: false # if force is set to true (default is false), a potential will be used to enforce the contact constraint

templates:
    - cif: CIF_PATH  # if only a path is provided, Boltz will find the best matchings
      force: true # optional, if force is set to true (default is false), a potential will be used to enforce the template
      threshold: DISTANCE_THRESHOLD # optional, controls the distance (in Angstroms) that the prediction can deviate from the template
    - cif: CIF_PATH
      chain_id: CHAIN_ID   # optional, specify which chain to find a template for
    - cif: CIF_PATH
      chain_id: [CHAIN_ID, CHAIN_ID]  # can be more than one
      template_id: [TEMPLATE_CHAIN_ID, TEMPLATE_CHAIN_ID]
    - pdb: PDB_PATH # if a pdb path is provided, Boltz will incrementally assign template chain ids based on the chain names in the PDB file (A1, A2, B1, etc)
      chain_id: [CHAIN_ID, CHAIN_ID]
      template_id: [TEMPLATE_CHAIN_ID, TEMPLATE_CHAIN_ID]
properties:
    - affinity:
        binder: CHAIN_ID

```

### Sequences and molecules

The sequences section has one entry per unique chain or molecule.
* Polymers: use `ENTITY_TYPE` equals to `protein`, `dna`, or `rna`, and provide a `sequence`.
* Ligands (non-polymers): use `ENTITY_TYPE` equals `ligand`, and provide either a `smiles` string or a `ccd` code (but not both).
* `CHAIN_ID`: unique identifier for each chain/molecule. If multiple identical entities exist, set id as a list (e.g. `[A, B]`).

For proteins:
* By default, an `msa` must be provided.
* If `--use_msa_server` is set, the MSA is auto-generated (so `msa` can be omitted).
* To use a precomputed custom MSA, set `msa: MSA_PATH` pointing to a `.a3m` file. If you have more than one protein chain, use a CSV format instead of a3m with two columns: `sequence` (protein sequence) and `key` (a unique identifier for matching rows across chains). Sequences with the same key are mutually aligned.
* To force single-sequence mode (not recommended, as it reduces accuracy), set `msa: empty`.

The `modifications` field is optional and allows specification of modified residues in polymers (`protein`, `dna`, or `rna`).  
- `position`: index of the residue (starting from 1)  
- `ccd`: CCD code of the modified residue (currently supported only for CCD ligands)  

The `cyclic` flag indicates whether a polymer chain (not ligands) is cyclic.

### Non-canonical residues

A residue that no one-letter code describes -- a post-translational modification,
a peptidomimetic building block, a D-amino acid -- is given as SMILES under
`noncanonical` and named in the sequence:

```yaml
sequences:
    - protein:
        id: A
        sequence: "MKWVT[X1]ISLLLFSSAYS"
        noncanonical:
          X1: 'N[C@@H](COP(=O)([O-])[O-])C(=O)O'
```

The SMILES must be the free amino acid, N-CA-C(=O)-OH, which is how the CCD
writes a component: that backbone is what is found in it, and the hydroxyl is
the atom that leaves when the residue enters the chain. The label may be written
bare (`MKWVTX1ISL`) or in brackets; brackets are clearer and are required for a
name that could be read as residues.

Each residue is typed as the canonical amino acid it is a version of, which is
inferred from its side chain and can be given instead:

```yaml
          X1: {smiles: 'N[C@@H](COP(=O)([O-])[O-])C(=O)O', parent: S}
```

That parent is what the MSA is searched with and what the trunk sees, while the
atoms stay the ones the SMILES describes. So a phosphoserine aligns as a serine
and is predicted with its phosphate.

Residues common enough to be worth a name need no SMILES at all, and are written
in the sequence directly:

* `pS`, `pT`, `pY` -- phosphoserine, phosphothreonine, phosphotyrosine, as the
  dianions they are at physiological pH.
* `dA` ... `dY` -- the D-amino acids. These are typed as their own letter, since
  chirality is not in the one-letter alphabet; what makes them D is a chiral
  constraint built from the molecule.
* `[ACE]`, `[FOR]`, `[NME]`, `[NH2]` -- terminal caps, which must be bracketed
  because `ACE` and `NME` are also three amino acids in a row.

The parent has two jobs, and `--noncanonical-parent` chooses how many of them
it gets. `msa` (the default) gives it only the alignment: it picks the MSA column
and the residue's token stays `UNK`, which is what this model is given for a CCD
modification. `type` also types the token as that amino acid. `type` is worth it
only where the parent is a fact -- a phosphoserine is a serine -- and costs a
great deal where it is a guess: on six PRETZEL peptides it gave 8.95 A against
1.47 on cyclosporin A and 7.98 against 1.46 on an analogue, whose N-methylated
residues were each typed on a side-chain similarity of 0.23 to 0.25. `res_type`
of a real amino acid together with `is_standard` false is a pairing no checkpoint
was trained on, and a confident wrong residue is worse to the trunk than an
unknown one. The parse log gives the similarity each parent was chosen on.

`align_as` overrides the letter a residue contributes to the sequence that is
searched, without touching its parent: `align_as: X` puts nothing in the query
for a residue whose parent is not to be trusted. Doing that automatically below
the similarity line was tried and is not better (1.63 A against 1.47 on the same
six), so the letter stays unless asked.

`--noncanonical-tokens` chooses how these residues are tokenized: `residue`
(default) gives the whole residue one token typed as its parent, as Boltz-2 does
for a CCD modification; `atom` gives every atom its own token, as Boltz-1 does
for any non-standard residue. Both work on either model.

### Peptides given as one SMILES

A macrocycle, a stapled peptide or any peptidomimetic is often handed around as
a single SMILES with no sequence attached. The `peptide` entity reads the
sequence back out of it:

```yaml
sequences:
    - peptide:
        id: A
        smiles: 'CC(=O)N[C@H]1CSC(Cl)c2nc3nc(n2)C(Cl)SC[C@H](NC(=O)...)C(=O)N'
```

No `msa` is given, so one is searched for, with `--use_msa_server` or a path, as
for any protein chain -- which is the point of reading the sequence out at all.
The sequence searched with is the one every residue's parent spells: the example
above is searched as `CPYVAGRATCLICX`, so a phosphoserine aligns as a serine and
a residue carried as SMILES aligns as the amino acid it is a version of. Setting
`msa: empty` works and turns that off.

It is rewritten, before anything else looks at it, into the entities above: a
protein chain whose residues are carried as non-canonical ones, a `ligand` for
any part that belongs to no residue, and a `bond` constraint for every
cross-link. Everything the sections above say then applies unchanged.

How it was read is written to `OUT_DIR/processed/inputs/NAME.peptide.yaml`: the
sequence, the parent of every residue and the evidence for it, what became a
ligand and every bond declared, above the input that was actually parsed. That
file holds no `peptide:` entity, so it can be edited and run directly to correct
anything in it.

What it does:

* Finds the backbone units (N-CA-C=O) and orders them along the chain, so
  N-methylated, alpha-substituted and proline-like residues are all residues.
* Names each one with boonza's template search, falling back to this fork's own
  side-chain inference. A residue that is exactly a canonical amino acid becomes
  its letter, a D one becomes `dX`, and anything else is carried as SMILES.
* Closes the chain itself: a backbone that closes on itself sets `cyclic`.
* Hands a ring shared by several residues -- a triazine or aryl staple -- over as
  a ligand bonded to each of them, because that is what a crosslinker is. A
  flexible bridge such as a disulfide is split between the residues it joins
  instead, each keeping its own half.
* Reads a C-terminal amide as an `[NH2]` cap.

`match_threshold` (default 0.5) is how much of a template boonza must cover
before its name for a residue is used. A SMILES holding two separate peptide
chains, or a branched backbone, is refused rather than guessed at: give each
chain its own entity and declare what joins them under `constraints`.

### Constraints

`constraints` is an optional field that allows you to specify additional information about the input structure. 


* The `bond` constraint specifies covalent bonds between two atoms (`atom1` and `atom2`). It is currently only supported for CCD ligands and canonical residues, `CHAIN_ID` refers to the id of the residue set above, `RES_IDX` is the index (starting from 1) of the residue (1 for ligands), and `ATOM_NAME` is the standardized atom name (can be verified in CIF file of that component on the RCSB website). For a SMILES ligand, Boltz names the atoms itself: `boltz atomname "<SMILES>" --png ligand.png` prints those names and draws the ligand labelled with them (add `--affinity` for the affinity binder, whose SMILES Boltz standardizes first). `boltz pointprobe` and `boltz screen` check that every bond atom exists before they run.

* The `pocket` constraint specifies the residues associated with binding interaction, where `binder` refers to the chain binding to the pocket (which can be a molecule, protein, DNA or RNA) and `contacts` is the list of chain and residue indices (starting from 1, or atom names if the chain is a molecule) that form the binding site for the `binder`. `max_distance` specifies the maximum distance (in Angstrom, supported between 4A and 20A with 6A as default) between any atom in the `binder` and any atom in each of the `contacts` elements. If `force` is set to true, a potential will be used to enforce the pocket constraint.

* The `contact` constraint specifies a contact between two residues or atoms, where `token1` and `token2` are the identifiers of the residues or atoms (in the format `[CHAIN_ID, RES_IDX/ATOM_NAME]`). `max_distance` specifies the maximum distance (in Angstrom, supported between 4A and 20A with 6A as default) between any pair of atoms in the two elements. If `force` is set to true, a potential will be used to enforce the contact constraint. 

### Templates
`templates` is optional and allows specification of structural templates for protein chains. At minimum, provide the path to a CIF or PDB file.

If you wish to explicitly define which of the chains in your YAML should be templated using this file, you can use the `chain_id` entry to specify them. If providing a PDB file, chain ids will be incrementally assigned to each subchain in a parent PDB chain resulting in template chain ids of A1, A2, B1, etc for PDB chains A and B. Make sure to look at the structure of the template PDB file to determine the corresponding value of `template_id` to provide. Whether a set of ids is provided or not, Boltz will find the best matching chains from the provided template. If you wish to explicitly define the mapping yourself, you may provide the corresponding `template_id`. 

For any template you provide, you can also specify a `force` flag which will use a potential to enforce that the backbone does not deviate excessively from the template during the prediction. When using `force` one must specify also the `threshold` field which controls the distance (in Angstroms) that the prediction can deviate from the template. 

### Properties (affinity)
`properties` is an optional field that allows you to specify whether you want to compute the affinity. If enabled, you must also provide the chain_id corresponding to the small molecule against which the affinity will be computed. Only one single small molecule can be specified for affinity computation. It must be a ligand chain (not a protein, DNA or RNA) and has to be at most 128 atoms counting heavy atoms and hydrogens kept by `RDKit RemoveHs`, however, we do not recommend running the affinity module with ligands significantly larger than 56 atoms (counted as above, limit set during training). At this point, Boltz only supports the computation of affinity of small molecules to protein targets, if ran with an RNA/DNA/co-factor target, the code will not crash but the output will be unreliable.


### Example

```yaml
version: 1
sequences:
  - protein:
      id: [A, B]
      sequence: MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTSGAESPNGIAQEDYESLVGGINFWAPPIVTTLSRKLRASGRSGDATASVLDVGCGTGLYSQLLLREFPRWTATGLDVERIATLANAQALRLGVEERFATRAGDFWRGGWGTGYDLVLFANIFHLQTPASAVRLMRHAAACLAPDGLVAVVDQIVDADREPKTPQDRFALLFAASMTNTGGGDAYTFQEYEEWFTAAGLQRIETLDTPMHRILLARRATEPSAVPEGQASENLYFQ
      msa: ./examples/msa/seq1.a3m
  - ligand:
      id: [C, D]
      ccd: SAH
  - ligand:
      id: [E, F]
      smiles: 'N[C@@H](Cc1ccc(O)cc1)C(=O)O'
```




## Options

The following options are available for the `predict` command:

    boltz predict input_path [OPTIONS]

Examples of common options include:

* Adding `--use_msa_server` flag, Boltz auto-generates the MSA using the mmseqs2 server. 

* Adding the `--use_potentials` flag, Boltz uses an inference time potential that significantly improve the physical quality of the poses. 

  Three of these potentials can be made stronger or weaker, in both Boltz-1 and Boltz-2: `--bond_guidance_weight` (default 0.15) for `bond` constraints, `--chiral_guidance_weight` (0.1) for stereocenters, and `--stereo_bond_guidance_weight` (0.05) for double bond geometry. Each sets the step size of that potential's guidance, the nudges toward satisfying it during sampling; 0 turns its guidance off, though it still counts when Boltz picks among its parallel candidates. They need `--use_potentials`.

  These weights only nudge the atoms they name toward a better geometry; they do not move a molecule the model has placed elsewhere. A stronger `--bond_guidance_weight` pulls just the two bonded atoms together, so if the model has not placed the ligand at its partner residue, raising it stretches the neighbouring bonds of both instead (for example the cysteine's CB-SG bond), and very high values can make the guidance unstable. Check the geometry around the bond, not only the bond length.

* To predict a structure using 10 recycling steps and 25 samples (the default parameters for AlphaFold3) use (note however that the prediction will take significantly longer): `--recycling_steps 10 --diffusion_samples 25`


| **Option**               | **Type**        | **Default**                 | **Description**                                                                                                                                                                     |
|--------------------------|-----------------|-----------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `--out_dir`              | `PATH`          | `./`                        | The path where to save the predictions.                                                                                                                                             |
| `--cache`                | `PATH`          | `~/.boltz`                  | The directory where to download the data and model. Will use environment variable `BOLTZ_CACHE` as an absolute path if set                                                          |
| `--checkpoint`           | `PATH`          | None                        | An optional checkpoint. Uses the provided Boltz-2 model by default.                                                                                                                 |
| `--devices`              | `INTEGER`       | `1`                         | The number of devices to use for prediction.                                                                                                                                        |
| `--accelerator`          | `[gpu,cpu,tpu]` | `gpu`                       | The accelerator to use for prediction.                                                                                                                                              |
| `--recycling_steps`      | `INTEGER`       | `3`                         | The number of recycling steps to use for prediction.                                                                                                                                |
| `--sampling_steps`       | `INTEGER`       | `200`                       | The number of sampling steps to use for prediction.                                                                                                                                 |
| `--diffusion_samples`    | `INTEGER`       | `1`                         | The number of diffusion samples to use for prediction.                                                                                                                              |
| `--max_parallel_samples` | `INTEGER` | `5`                       | maximum number of samples to predict in parallel. |
| `--step_scale`           | `FLOAT`         | `1.638` for Boltz-1 and `1.5` for Boltz-2                     | The step size is related to the temperature at which the diffusion process samples the distribution. The lower the higher the diversity among samples (recommended between 1 and 2). |
| `--output_format`        | `[pdb,mmcif,mae,dms]` | `mae`                 | The output format to use for the predictions. `mae` (Maestro) and `dms` (Desmond) also keep every bond with its order and every atom with its formal charge, which PDB and mmCIF drop. Protein residues are in their pH 7 states: Asp and Glu -1, Lys and Arg +1, His neutral (HIE). |
| `--num_workers`          | `INTEGER`       | `2`                         | The number of dataloader workers to use for prediction.                                                                                                                             |
| `--method`          | str       | None                         | The method to use for prediction.                                                                                                                             |
| `--preprocessing-threads`          | `INTEGER`       | `multiprocessing.cpu_count()` | The number of threads to use for preprocessing.                                                                                                                             |
| `--affinity_mw_correction`          | `FLAG`       | `False` | Whether to add the Molecular Weight correction to the affinity value head.                                                                                                                             |
| `--sampling_steps_affinity`          | `INTEGER`       | `200` | The number of sampling steps to use for affinity prediction.                                                                                                                             |
| `--diffusion_samples_affinity`          | `INTEGER`       | `5` | The number of diffusion samples to use for affinity prediction.                                                                                                                             |
| `--affinity_checkpoint`          | `PATH`          | None | An optional checkpoint for affinity. Uses the provided Boltz-2 model by default.                                                                                                                             |
| `--max_msa_seqs`          | `INTEGER`       | `8192` |The maximum number of MSA sequences to use for prediction.                                                                                                                             |
| `--subsample_msa`          | `FLAG`       | `False` | Whether to subsample the MSA.                                                                                                                             |
| `--num_subsampled_msa`          | `INTEGER`       | `1024` | The number of MSA sequences to subsample.                                                                                                                             |
| `--no_kernels`          | `FLAG`       | `False` | Whether to not use trifast kernels for triangular updates..                                                                                                                             |
| `--override`             | `FLAG`          | `False`                     | Whether to override existing predictions if found.                                                                                                                                  |
| `--use_msa_server`       | `FLAG`          | `False`                     | Whether to use the msa server to generate msa's.                                                                                                                                    |
| `--msa_server_url`       | str             | `https://api.colabfold.com` | MSA server url. Used only if --use_msa_server is set.                                                                                                                               |
| `--msa_pairing_strategy` | str             | `greedy`                    | Pairing strategy to use. Used only if --use_msa_server is set. Options are 'greedy' and 'complete'                                                                                  |
| `--use_potentials`        | `FLAG`          | `False`                     | Whether to run the original Boltz-2 model using inference time potentials.                                                                                                        |
| `--bond_guidance_weight` | `FLOAT` | `0.15` | With `--use_potentials`, how strongly guidance pulls the two atoms of each `bond` constraint to within 2 Å of each other. |
| `--chiral_guidance_weight` | `FLOAT` | `0.1` | With `--use_potentials`, how strongly guidance keeps each stereocenter as the input specifies it. |
| `--stereo_bond_guidance_weight` | `FLOAT` | `0.05` | With `--use_potentials`, how strongly guidance keeps each double bond's E/Z geometry as the input specifies it. |
| `--write_full_pae`       | `FLAG`          | `False`                     | Whether to save the full PAE matrix as a file.                                                                                                                                      |
| `--write_full_pde`       | `FLAG`          | `False`                     | Whether to save the full PDE matrix as a file.                                                                                                                                      |

## Output

After running the model, the generated outputs are organized into the output directory following the structure below:
```
out_dir/
├── structures/                                                # Every predicted structure of the run, in one flat folder
    ├── [input_file1]_model_0.cif
    ...
    └── [input_file2]_model_0.cif
├── lightning_logs/                                            # Logs generated during training or evaluation
├── predictions/                                               # Contains the model's predictions
    ├── [input_file1]/
        ├── [input_file1].yaml                                 # A copy of the input file (.yaml or .fasta), for the record
        ├── [input_file1]_model_0.cif                          # The predicted structure in CIF format, with the inclusion of per token pLDDT scores
        ├── confidence_[input_file1]_model_0.json              # The confidence scores (confidence_score, ptm, iptm, ligand_iptm, protein_iptm, complex_plddt, complex_iplddt, chains_ptm, pair_chains_iptm)
        ├── affinity_[input_file1].json                        # The affinity scores (affinity_pred_value, affinity_probability_binary, affinity_pred_value1, affinity_probability_binary1, affinity_pred_value2, affinity_probability_binary2)

        ├── pae_[input_file1]_model_0.npz                      # The predicted PAE score for every pair of tokens
        ├── pde_[input_file1]_model_0.npz                      # The predicted PDE score for every pair of tokens
        ├── plddt_[input_file1]_model_0.npz                    # The predicted pLDDT score for every token
        ├── timing_[input_file1].json                          # How long each stage of the prediction took
        ├── timing_affinity_[input_file1].json                 # How long each stage of the affinity prediction took
        ...
        └── [input_file1]_model_[diffusion_samples-1].cif      # The predicted structure in CIF format
        ...
    └── [input_file2]/
        ...
└── processed/                                                 # Processed data used during execution 
```
The `predictions` folder contains a unique folder for each input file. The input folders contain `diffusion_samples` predictions saved in the output_format ordered by confidence score as well as additional files containing the predictions of the confidence model and affinity model. The `processed` folder contains the processed input files that the model uses during inference. The `structures` folder holds a copy of every predicted structure of the run together, named `[input_file]_model_[n]`, so they can be loaded or passed on without walking the folder per input; the originals stay in `predictions`. A run of `boltz pointprobe` or `boltz screen`, which predicts many inputs at once, gathers all of them there.

Each output folder includes a confidence `.json` file with aggregated confidence scores for that sample. Its structure is:
```yaml
{
    "confidence_score": 0.8367,       # Aggregated score used to sort the predictions, corresponds to 0.8 * complex_plddt + 0.2 * iptm (ptm for single chains)
    "ptm": 0.8425,                    # Predicted TM score for the complex
    "iptm": 0.8225,                   # Predicted TM score when aggregating at the interfaces
    "ligand_iptm": 0.0,               # ipTM but only aggregating at protein-ligand interfaces
    "protein_iptm": 0.8225,           # ipTM but only aggregating at protein-protein interfaces
    "complex_plddt": 0.8402,          # Average pLDDT score for the complex
    "complex_iplddt": 0.8241,         # Average pLDDT score when upweighting interface tokens
    "complex_pde": 0.8912,            # Average PDE score for the complex
    "complex_ipde": 5.1650,           # Average PDE score when aggregating at interfaces  
    "chains_ptm": {                   # Predicted TM score within each chain
        "0": 0.8533,
        "1": 0.8330
    },
    "pair_chains_iptm": {             # Predicted (interface) TM score between each pair of chains
        "0": {
            "0": 0.8533,
            "1": 0.8090
        },
        "1": {
            "0": 0.8225,
            "1": 0.8330
        }
    }
}
```
`confidence_score`, `ptm` and `plddt` scores (and their interface and individual chain analogues) have a range of [0, 1], where higher values indicate higher confidence. `pde` scores have a unit of angstroms, where lower values indicate higher confidence.

With `--output_format mae` or `dms`, each structure file also carries its confidence summary, so the scores stay with the structure wherever it is loaded. They keep their names with a `boltz_` prefix, and the per-chain scores are named by chain rather than by chain index. In an MAE file they are properties of the structure (`r_boltz_confidence_score`, `r_boltz_chain_ptm_A`, `r_boltz_pair_chains_iptm_A_B`, ...); in a DMS file they are columns of the `msys_ct` table (`boltz_confidence_score`, `boltz_chain_ptm_A`, ...). msys reads both as the same structure properties.

Each output folder also includes a timing `.json` file with how long each stage of the prediction took, in seconds, and a second one for the affinity prediction when it is requested. On a GPU, the device is synchronized at every stage boundary, so each stage is timed accurately. Its structure is (times from a CPU run):
```yaml
{
    "id": "input_file1",
    "device": "cpu",
    "preprocessing": {                      # Once per input, before the model runs (null in the affinity file)
        "msa_server_seconds": 0.6782,       # Waiting on the MSA server, 0 when the MSA is provided
        "parse_and_dump_seconds": 0.09,     # Parsing the input and writing its processed files
        "total_seconds": 0.7683
    },
    "run": {                                # Once per run, shared by every input in it
        "download_seconds": 0.0,            # Downloading the weights and CCD data, 0 once they are cached
        "model_load_seconds": 10.2444       # Loading the checkpoint
    },
    "prediction": {                         # Each stage, with how many times it ran
        "data_loading": {"seconds": 0.0783, "calls": 1},          # Reading the input and building its features
        "input_embedding": {"seconds": 0.0285, "calls": 5},
        "template_module": {"seconds": 0.1464, "calls": 4},       # Once per recycling step
        "msa_module": {"seconds": 0.4325, "calls": 4},            # Once per recycling step
        "pairformer": {"seconds": 6.7869, "calls": 4},            # Once per recycling step
        "distogram": {"seconds": 0.0003, "calls": 1},
        "diffusion_conditioning": {"seconds": 0.0202, "calls": 1},
        "diffusion_sampling": {"seconds": 21.9486, "calls": 1},   # Every sampling step of every diffusion sample
        "confidence": {"seconds": 0.2269, "calls": 1},
        "forward_total": {"seconds": 29.5947, "calls": 1},        # The whole model, including the stages above
        "predict_step_total": {"seconds": 29.5948, "calls": 1},   # The model and turning its output into predictions
        "write_outputs": {"seconds": 0.0071, "calls": 1}          # Writing the structure and confidence files
    }
}
```

The output affinity `.json` file is organized as follows:
```yaml
{
    "affinity_pred_value": 0.8367,             # Predicted binding affinity from the ensemble model
    "affinity_probability_binary": 0.8425,     # Predicted binding likelihood from the ensemble model
    "affinity_pred_value1": 0.8225,            # Predicted binding affinity from the first model of the ensemble
    "affinity_probability_binary1": 0.0,       # Predicted binding likelihood from the first model in the ensemble
    "affinity_pred_value2": 0.8225,            # Predicted binding affinity from the second model of the ensemble
    "affinity_probability_binary2": 0.8402,    # Predicted binding likelihood from the second model in the ensemble
}
```

There are two main predictions in the affinity output: `affinity_pred_value` and `affinity_probability_binary`. They are trained on largely different datasets, with different supervisions, and should be used in different contexts. 

The `affinity_probability_binary` field should be used to detect binders from decoys, for example in a hit-discovery stage. It's value ranges from 0 to 1 and represents the predicted probability that the ligand is a binder.

The `affinity_pred_value` aims to measure the specific affinity of different binders and how this changes with small modifications of the molecule (*note that this implies that it should only be used when comparing different active molecules, not inactives*). This should be used in ligand optimization stages such as hit-to-lead and lead-optimization. It reports a binding affinity value as `log10(IC50)`, derived from an `IC50` measured in `μM`. Lower values indicate stronger predicted binding, for instance:
- IC50 of $10^{-9}$ M $\longrightarrow$ our model outputs $-3$ (strong binder)
- IC50 of $10^{-6}$ M $\longrightarrow$ our model outputs $0$ (moderate binder)
- IC50 of $10^{-4}$ M $\longrightarrow$ our model outputs $2$ (weak binder / decoy)

You can convert the model's output to pIC50 in `kcal/mol` by using `y --> (6 - y) * 1.364` where `y` is the model's prediction.


## Authentication to MSA Server

When using the `--use_msa_server` option with a server that requires authentication, you can provide credentials in one of two ways:

### 1. Basic Authentication

- Use the CLI options `--msa_server_username` and `--msa_server_password`.
- Or, set the environment variables:
  - `BOLTZ_MSA_USERNAME` (for the username)
  - `BOLTZ_MSA_PASSWORD` (for the password, recommended for security)

**Example:**
```bash
export BOLTZ_MSA_USERNAME=myuser
export BOLTZ_MSA_PASSWORD=mypassword
boltz predict ... --use_msa_server
```
Or:
```bash
boltz predict ... --use_msa_server --msa_server_username myuser --msa_server_password mypassword
```

### 2. API Key Authentication

- Use the CLI options `--api_key_header` (default: `X-API-Key`) and `--api_key_value` to specify the header and value for API key authentication.
- Or, set the API key value via the environment variable `MSA_API_KEY_VALUE` (recommended for security).

**Example using CLI:**
```bash
boltz predict ... --use_msa_server --api_key_header X-API-Key --api_key_value <your-api-key>
```

**Example using environment variable:**
```bash
export MSA_API_KEY_VALUE=<your-api-key>
boltz predict ... --use_msa_server --api_key_header X-API-Key
```
If both the CLI option and environment variable are set, the CLI option takes precedence.

> If your server expects a different header, set `--api_key_header` accordingly (e.g., `--api_key_header X-Gravitee-Api-Key`).

---

**Note:**  
Only one authentication method (basic or API key) can be used at a time. If both are provided, the program will raise an error.


## Fasta format (deprecated)

FASTA format is still supported but is deprecated and only supports a limited subset of features compared to YAML.

| Feature  | Fasta              | YAML    |
| -------- |--------------------| ------- |
| Polymers | :white_check_mark: | :white_check_mark:   |
| Smiles   | :white_check_mark: | :white_check_mark:   |
| CCD code | :white_check_mark: | :white_check_mark:   |
| Custom MSA | :white_check_mark: | :white_check_mark:   |
| Modified Residues | :x:                |  :white_check_mark: |
| Covalent bonds | :x:                | :white_check_mark:   |
| Pocket conditioning | :x:                | :white_check_mark:   |
| Affinity | :x:                | :white_check_mark:   |


It contain entries as follows:

```
>CHAIN_ID|ENTITY_TYPE|MSA_PATH
SEQUENCE
```

The `CHAIN_ID` is a unique identifier for each input chain. The `ENTITY_TYPE` can be one of `protein`, `dna`, `rna`, `smiles`, `ccd` (note that we support both smiles and CCD code for ligands). The `MSA_PATH` is only applicable to proteins. By default, MSA's are required, but they can be omited by passing the `--use_msa_server` flag which will auto-generate the MSA using the mmseqs2 server. If you wish to use a custom MSA, use it to set the path to the `.a3m` file containing a pre-computed MSA for this protein. If you wish to explicitly run single sequence mode (which is generally advised against as it will hurt model performance), you may do so by using the special keyword `empty` for that protein (ex: `>A|protein|empty`). For custom MSA, you may wish to indicate pairing keys to the model. You can do so by using a CSV format instead of a3m with two columns: `sequence` with the protein sequences and `key` which is a unique identifier indicating matching rows across CSV files of each protein chain.

For each of these cases, the corresponding `SEQUENCE` will contain an amino acid sequence (e.g. `EFKEAFSLF`), a sequence of nucleotide bases (e.g. `ATCG`), a smiles string (e.g. `CC1=CC=CC=C1`), or a CCD code (e.g. `ATP`), depending on the entity.

As an example:

```yaml
>A|protein|./examples/msa/seq1.a3m
MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTSGAESPNGIAQEDYESLVGGINFWAPPIVTTLSRKLRASGRSGDATASVLDVGCGTGLYSQLLLREFPRWTATGLDVERIATLANAQALRLGVEERFATRAGDFWRGGWGTGYDLVLFANIFHLQTPASAVRLMRHAAACLAPDGLVAVVDQIVDADREPKTPQDRFALLFAASMTNTGGGDAYTFQEYEEWFTAAGLQRIETLDTPMHRILLARRATEPSAVPEGQASENLYFQ
>B|protein|./examples/msa/seq1.a3m
MVTPEGNVSLVDESLLVGVTDEDRAVRSAHQFYERLIGLWAPAVMEAAHELGVFAALAEAPADSGELARRLDCDARAMRVLLDALYAYDVIDRIHDTNGFRYLLSAEARECLLPGTLFSLVGKFMHDINVAWPAWRNLAEVVRHGARDTSGAESPNGIAQEDYESLVGGINFWAPPIVTTLSRKLRASGRSGDATASVLDVGCGTGLYSQLLLREFPRWTATGLDVERIATLANAQALRLGVEERFATRAGDFWRGGWGTGYDLVLFANIFHLQTPASAVRLMRHAAACLAPDGLVAVVDQIVDADREPKTPQDRFALLFAASMTNTGGGDAYTFQEYEEWFTAAGLQRIETLDTPMHRILLARRATEPSAVPEGQASENLYFQ
>C|ccd
SAH
>D|ccd
SAH
>E|smiles
N[C@@H](Cc1ccc(O)cc1)C(=O)O
>F|smiles
N[C@@H](Cc1ccc(O)cc1)C(=O)O
```



## Troubleshooting

 - When running on old NVIDIA GPUs, you may encounter an error related to the `cuequivariance` library. In this case, you should run the model with the `--no_kernels` flag, which will disable the use of the `cuequivariance` library and allow the model to run without it. This may result in slightly lower performance, but it will allow you to run the model on older hardware.
