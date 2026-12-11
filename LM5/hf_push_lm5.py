"""Create Stavion-Colquitt/MIDI-GPT-LM5-A, -B and the Space MIDI-GPT-LM5 (all PRIVATE) and upload them.

Visibility is changed by Stavion's say-so only. generated/ and __pycache__ are not uploaded.
    py -3.12 hf_push_lm5.py
"""
import os
from huggingface_hub import HfApi

H = os.path.dirname(os.path.abspath(__file__))
api = HfApi()
IGN = ["generated/*", "generated/**", "**/__pycache__/**", "__pycache__/**"]
for v in ("A", "B"):
    repo = f"Stavion-Colquitt/MIDI-GPT-LM5-{v}"
    api.create_repo(repo, repo_type="model", private=True, exist_ok=True)
    info = api.upload_folder(folder_path=os.path.join(H, f"hf_export_lm5_{v}"), repo_id=repo, repo_type="model",
                             ignore_patterns=IGN, commit_message=f"LM 5 {v}: 43M GPT, 4-bar block format (step 47,000)")
    print(repo, "->", getattr(info, "commit_url", info), "| private:", api.model_info(repo).private)
sp = "Stavion-Colquitt/MIDI-GPT-LM5"
api.create_repo(sp, repo_type="space", space_sdk="static", private=True, exist_ok=True)
info = api.upload_folder(folder_path=os.path.join(os.path.dirname(H), "midi-gpt-lm5-space"), repo_id=sp, repo_type="space",
                         ignore_patterns=IGN, commit_message="LM 5 A vs B test Space (ONNX in the browser)")
print(sp, "->", getattr(info, "commit_url", info), "| private:", api.space_info(sp).private)
for r, t in ((f"Stavion-Colquitt/MIDI-GPT-LM5-{v}", "model") for v in ("A", "B")):
    print(r, sorted(api.list_repo_files(r, repo_type=t)))
print(sp, sorted(api.list_repo_files(sp, repo_type="space")))
