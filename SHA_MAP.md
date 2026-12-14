# SHA map of the scripts

Each result file records the SHA-256 of the scripts that produced it. The scripts in `code/` differ from those originals only in comments, docstrings, human-readable strings (messages, notes, verdict words), default data folders (now relative, still overridable by environment variables; the parent-folder variable is named `H15_DATA`) and, where a script hashed its own specification, the hash expression replaced by the literal hash it produced (the hashed originals are not in this package). `AST equal` compares the syntax trees with docstrings removed and every string constant masked.

| Script | SHA-256 recorded in results (original) | SHA-256 in this package | AST equal | Spec-hash substitutions | String constants changed |
|---|---|---|---|---|---|
| `h15lib.py` | `2d5c5d6c47888cfc` | `2a5954428e6335bf` | yes | 0 | 1 |
| `ctm_lib.py` | `3bda70507710ec15` | `dd5fa859ee8a7d01` | yes | 0 | 0 |
| `bench_data.py` | `7b48bc8d03451174` | `b7bd0be2a7d19f3f` | no: the three default data folders are now os.path.join("data", ...) calls instead of string literals; nothing else differs | 0 | n/a |
| `bench_dev.py` | `45996d4378a488aa` | `cf84809a2be997d0` | yes | 0 | 1 |
| `bench_lib.py` | `ba71d8cd0a0ce15f` | `07749d61c4c6ccb1` | yes | 0 | 0 |
| `bench_regress_paths.py` | `fe9f56c05ee9c516` | `b585b31508b92491` | yes | 0 | 3 |
| `bench_run.py` | `0417f0b69ab90af4` | `2e9963db7c85523a` | yes | 1 | 3 |
| `bench_tables.py` | `858443e2b9572a51` | `16d1bac40975feaa` | yes | 1 | 0 |
| `m1_lib.py` | `e4946b0c5daa2bc7` | `855d2eb3628d5e92` | yes | 0 | 0 |
| `m1_regress.py` | `d40b4e03ef38e018` | `83b791347286ab16` | yes | 0 | 2 |
| `m1_run.py` | `5a055d9218e950d5` | `a43f6a03553664aa` | yes | 1 | 4 |
| `m1_tables.py` | `ac9e27c0d9b794bb` | `a4d1f50b980327d7` | yes | 1 | 12 |
| `pa1_pilot.py` | `4a76d29a68522520` | `4d8b04e1b9e0942e` | yes | 1 | 4 |
| `pa1_gates.py` | `8f4f682d141e452d` | `d0b7f4b35e9eab4e` | yes | 1 | 7 |
| `pa1_cic_repro_check.py` | `961c2c2519891352` | `261abe0abb79fc31` | yes | 0 | 4 |
| `q1p_common.py` | `b8287f1ba73c118a` | `c6a44524358b3c07` | yes | 1 | 0 |
| `q1p_v.py` | `888f3216f15bc378` | `c25ab41ec985757a` | yes | 0 | 0 |
| `q1p_a.py` | `d537293e43008ecd` | `e359d98d8e238b33` | yes | 0 | 0 |
| `q1p_f.py` | `36ed42c57c071eaf` | `9652714346f9dc4f` | yes | 0 | 0 |
| `q1p_gates.py` | `126454ba7403214b` | `c89bce073ef58603` | yes | 1 | 4 |
| `pilot_aggregate.py` | `3c77052d9fd68e26` | `a0d8ae1622c96d4e` | yes | 0 | 1 |
| `cic_aggregate.py` | `7504c302fd59cf95` | `7c2aaf95ac58dfa4` | yes | 0 | 4 |
| `cic_confirm.py` | `1c484d217c73902c` | `4cd3654bcfad2864` | yes | 0 | 9 |
| `s1d2_main.py` | `34394d03c2405e5d` | `99d11727b89d1e20` | yes | 0 | 2 |
| `s1c2_selfcheck.py` | `4361a4cd3e9a1e1f` | `a085d67a1c214c5a` | yes | 0 | 1 |
| `r3_run.py` | `857053cca5e890ef` | `91182763357356b7` | yes | 1 | 0 |
| `design_numbers.py` | `edb1939fc4e4f1b2` | `edb1939fc4e4f1b2` | yes | 0 | 0 |
| `jisa_figs.py` | `f8b70931fee47592` | `f8b70931fee47592` | yes | 0 | 0 |
