# Cross-lingual FrameNet translation annotations

In this directory we list the annotations for the German, Italian, and Chinese translations.

| Language | File |
|---|---|
| German | `german_annotations.csv` |
| Italian | `italian_annotations.csv`|
| Chinese | `chinese_annotations.csv` |

Each workbook contains the English filler, its translation, and two annotators' ratings for semantic fidelity and naturalness. The supplied tables cover the eight selected frames, three selected frame elements per frame, and three candidate fillers per frame element. The columns  are `frame`, `frame_element`, `english_filler`, `translation`, `annotator_1_semantic_fidelity`, `annotator_1_naturalness`, `annotator_2_semantic_fidelity`, `annotator_2_naturalness`, and `score_scale`.

Additionally:

| Language | File |
|---|---|
| ga_la_sw | `frame_labels_ga_la_sw.csv` |


On another level of human curation, we include also the translations for the selected frame elements for Latin, Modern Irish (i.e., gaelic) And Swahili. They are in the `ga_la_sw` subfolder. For the translations of the lexical FE fillers (three per frame element), please reference the table provided in the appendix in the paper.

The experiment scripts do not currently load these datasets, but these are included here to account for provenance and to form the backbone of our multi-lingual approach. Their prompt stimuli and translations are reported in the Python scripts. So, the files in this subfolder are not required to reproduce the experiments.

**N.B.** FrameNet frame and FE names in the translation files are identifiers from Berkeley FrameNet 1.7. On the other hand, the translated expressions are curated lexical cues for the candidate English conterparts; they are not FrameNet lexical units and they constitute one of the main additions and contributions of our resource, with the aim of compiling a cross-lingual FrameNet-based dataset.

