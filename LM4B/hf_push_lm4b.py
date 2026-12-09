"""Create Stavion-Colquitt/MIDI-GPT-LM4B (private) and upload hf_export_lm4b/. Adapts hf_push_lm4.py.

The repo stays private on purpose: Stavion makes it public himself, together with the GitHub release.
generated/ output and __pycache__ are not uploaded.

    py -3.12 hf_push_lm4b.py
"""
import os
from huggingface_hub import HfApi
api = HfApi(); repo = "Stavion-Colquitt/MIDI-GPT-LM4B"
api.create_repo(repo, repo_type="model", private=True, exist_ok=False)
d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf_export_lm4b")
info = api.upload_folder(folder_path=d, repo_id=repo, repo_type="model", ignore_patterns=["generated/*", "generated/**", "**/__pycache__/**"],
                         commit_message="LM 4B: tempo-stratified fine-tune of LM 4 (step 2000) + tempo lock")
print("uploaded:", info.commit_url if hasattr(info, "commit_url") else info)
print("repo url: https://huggingface.co/" + repo)
print("repo is", "PRIVATE" if api.model_info(repo).private else "PUBLIC")
print(sorted(api.list_repo_files(repo)))
