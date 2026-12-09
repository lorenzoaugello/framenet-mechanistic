# Cross-lingual FrameNet translation annotations

In this directory we list the annotations for the German, Italian, and Chinese translations.

| Language | File |
|---|---|
| German | `german_annotations.csv` |
| Italian | `italian_annotations.csv`|
| Chinese | `chinese_annotations.csv` |

Each csv file contains the English filler (FE component), its translation, and annotations and ratings for semantic fidelity and naturalness from the two annotators included for each language. The supplied tables cover the eight selected frames, three selected frame elements per frame, and three candidate fillers per frame element. The columns  are `frame`, `frame_element`, `english_filler`, `translation`, `annotator_1_semantic_fidelity`, `annotator_1_naturalness`, `annotator_2_semantic_fidelity`, `annotator_2_naturalness`, and `score_scale`.

For a definition and a distinction between frames, frame elements and fillers, we reference the paper (in particular, see the Introduction and the Data section).

Additionally:

| Language | File |
|---|---|
| ga_la_sw | `frame_labels_ga_la_sw.csv` |


On another level of human curation, we include also the translations for the selected frame elements for Latin, Modern Irish (i.e., gaelic) and Swahili. They are in the `ga_la_sw` subfolder. For the translations of the lexical FE fillers (three per frame element), please reference the table provided in the appendix in the paper. The same information is also stored in detail in this repository in the `additional_languages` subfolder, where a csv file includes all the translations obtained for Modern Irish, Latin and Swahili.

The experiment script for the main primary languages do not currently load these datasets, but these are included here to account for provenance and to form the backbone of our multi-lingual approach. Their prompt stimuli and translations are reported in the Python scripts. So, the files in this subfolder are not required to reproduce the experiments. 

For the experiments for the additional languages, please consult the README in that specific subfolder, as it gives instructions on how to run the script that reads the lexical information and creates the prompts for the models.

**N.B.** FrameNet frame and FE names in the translation files are identifiers from Berkeley FrameNet 1.7. On the other hand, the translated expressions are curated lexical cues for the candidate English conterparts; they are not FrameNet lexical units and they constitute one of the main additions and contributions of our resource, with the aim of compiling a cross-lingual FrameNet-based dataset.

