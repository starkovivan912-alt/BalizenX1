# Third-Party Licenses and Data Provenance

This file records third-party code and dataset sources used or considered by BalizenX1.

## PRoX-AI

- Project: [PRoX-AI](https://github.com/PRoX2011/PRoX-AI)
- Author: PRoX2011
- License declared by the PRoX-AI repository: MIT License
- Use in BalizenX1: code and implementation ideas may be reused or adapted under the MIT terms.
- Requirement: retain the copyright notice and permission notice in copies or substantial portions of the MIT-licensed code.
- Important: the MIT license on the PRoX-AI software does **not** automatically apply to datasets referenced by its configuration.

The MIT license text supplied for PRoX-AI is reproduced below.

### MIT License

Copyright (c) 2026 PRoX2011

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Dataset sources referenced by PRoX-AI

The following sources appear in the PRoX-AI `datasets.json`. They are recorded as candidate sources only; this list does not mean they have been downloaded into BalizenX1 or approved for use.

| Dataset | Upstream repository | Intended role | License review |
|---|---|---|---|
| FineWeb-Edu | [HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | Pretraining text | Not verified |
| Wikipedia (English) | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Pretraining text | Not verified |
| Simple Wikipedia | [wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) | Pretraining text | Not verified |
| peS2o | [allenai/peS2o](https://huggingface.co/datasets/allenai/peS2o) | Scientific text | Not verified |
| Cosmopedia v2 | [HuggingFaceTB/smollm-corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | Synthetic educational text | Not verified |
| SODA | [allenai/soda](https://huggingface.co/datasets/allenai/soda) | Dialogue data | Not verified |
| SmolTalk | [HuggingFaceTB/smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | Instruction tuning | Not verified |
| UltraChat 200k | [HuggingFaceH4/ultrachat_200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | Multi-turn conversations | Not verified |
| Dolly 15k | [databricks/databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | Instruction tuning | Not verified |
| OpenAssistant OASST2 | [OpenAssistant/oasst2](https://huggingface.co/datasets/OpenAssistant/oasst2) | Assistant conversations | Not verified |
| HelpSteer2 | [nvidia/HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) | Response preference / quality data | Not verified |
| No Robots | [HuggingFaceH4/no_robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots) | Instruction tuning | Not verified |
| SciQ | [allenai/sciq](https://huggingface.co/datasets/allenai/sciq) | Science QA | Not verified |
| SQuAD v2 | [rajpurkar/squad_v2](https://huggingface.co/datasets/rajpurkar/squad_v2) | Context-based QA | Not verified |

## Rules for adding datasets to BalizenX1

Before a dataset is downloaded, transformed, used for training, or redistributed:

1. Check the dataset card and the exact license for the selected version and files.
2. Check whether commercial use, modification, translation, and redistribution are permitted.
3. Record the dataset name, version or commit, source URL, license identifier, and any required attribution.
4. Keep source datasets and generated/translated derivatives traceable to their origins.
5. Do not assume that a repository's software license also covers its data.
6. Keep validation and test examples separate from training data.

A dataset marked `commercial: false` in the PRoX-AI configuration must not be treated as commercially cleared. The configuration flag is a project-level restriction and is not a substitute for reading the upstream dataset's legal terms.

## Current status

- PRoX-AI software license: MIT, based on the license text provided for review.
- Dataset licenses: pending individual verification.
- Dataset usage in BalizenX1: not confirmed by this document.
