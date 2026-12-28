# Inventory synchronization and perishable loss

Reproducibility materials for **Fresher Inventory Data Can Increase Perishable Loss: The Roles of State Assimilation and Release Stability**.

The study separates inventory-estimation accuracy from operational performance under specified replenishment rules. Improved state estimates can coexist with higher expiry losses at comparable mean service. The materials support conditional simulation results, not industrial validation or an optimal control policy.

## Reproduce the checks

Use Python 3.12 and run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python verify_repository.py
python prepare_data.py
python inventory_assimilation/tests.py
python usda_extension/tests.py
```

Large replication CSV files are supplied as losslessly compressed `.csv.gz.partNN` files to keep each browser-uploaded file small. `prepare_data.py` restores their exact original paths and verifies the uncompressed SHA-256 values before the scientific scripts use them. All scientific source files and restored outcomes retain their original bytes. No new policy evaluations were generated for this repository publication.

## Files and interpretation

- `inventory_assimilation/`: factory, observer, release rules, fixed protocols, training and validation records, main outcomes and sensitivity outcomes.
- `usda_extension/`: annual-profile experiment, public USDA source text, extraction script, frozen profile assumptions and outcomes.
- `source/`: original factory and controller snapshot required by parity verification.
- `paper/tables/`: all supplementary tables S1–S20.
- `paper/tables_usda/`: all supplementary tables S21–S25.
- `paper/figures/`: five figures in PDF and PNG.
- `Supplementary_Methods.docx`: supplementary methods, development accounting and interpretation.
- `Observer_Tests.txt` and `Annual_Profile_Tests.txt`: successful functional-verification records.
- `MANIFEST_SHA256.json`: checksums of the uploaded files.

The main test uses 512 paired replications in each of 64 conditions. The separate annual extension adds 65,536 evaluations; the combined study accounting is 325,632 new factory-policy evaluations including training and validation. These counts are not independently observed plants or years.

USDA national monthly ice-cream production supplies only the expected seasonal shape. Daily requests and operating outcomes remain simulated. The annual profile and flat reference do not reproduce a relevant daily-loss increase with comparable mean service. Do not pool annual contrasts with the 56-day stress-test contrasts. The partial economic table's 48 additional updates applies only to the 56-day comparison.

## Reanalysis and full reruns

Read `usda_extension/README.md` and `inventory_assimilation/protocol.json` for the assumptions, seeds, source locks and stage-specific instructions. After `prepare_data.py`, annual inference can be regenerated from the supplied outcomes:

```bash
python usda_extension/analyze.py
```

Perform output-regenerating analyses and full reruns in a separate working copy to preserve this release. The existing runners refuse to overwrite replication data and enforce source locks. A functional check is not a full regeneration of the study.

The manuscript, editorial redlines, title page, cover letter and submission correspondence are maintained separately and are not published here. This is a public repository associated with its GitHub account, not an anonymous review link. No archived DOI, acceptance, completed journal submission or general reuse license is asserted. The government source is separately attributed in `usda_extension/README.md`.
