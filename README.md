# data/

The data are **not stored in this repository** (size, and the files contain Reddit comments with usernames).

| Folder | Contents |
| --- | --- |
| `raw/` (create it) | monthly files `RS_*.csv` (submissions) and `RC_*.csv` (comments) from the Reddit dump |
| `processed/` (create it) | `combined_reddit_*.csv` (after `to_csv.py`) and `cleaned_combined_reddit_*.csv` (after `bot_filter.py`) |

Download the dataset (Homework #2) from Google Drive:

* cleaned dataset: https://drive.google.com/drive/folders/1G6WGvcv5MNgeSgrbYxeZlhPq5JObKeo3?usp=share_link
* enriched table with derived columns: https://drive.google.com/drive/folders/1YzdpvBRLmy3M4jRvDpK4XZYYMAeNSSNj?usp=share_link

and put the two `cleaned_combined_reddit_*.csv` files into `data/processed/`.

Note: the HW#2 cleaned files cover the four largest communities (r/singularity, r/ArtificialInteligence, r/aiwars, r/doomer;
1,617,751 comments, 65,582 submissions). The full study (HW#3 notebook) adds r/artificial, r/AiChatGPT and r/claude
(1,717,150 comments, 77,504 submissions in total).
