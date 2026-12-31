"""
The 6 models under test, as Bedrock Catalogs slugs.
Kept as a list of (display_name, slug) so output tables show friendly names.
"""
MODELS = [
    ("Qwen3-Coder-30B-A3B-Instruct",   "qwen.qwen3-coder-30b-a3b-v1:0"),
    ("Nova 2 Lite",         "global.amazon.nova-2-lite-v1:0"),
    ("Ministral 3B",        "mistral.ministral-3-3b-instruct"),
    ("NVIDIA Nemotron 3 Super 120B A12Bc", "nvidia.nemotron-super-3-120b"),
    ("MiniMax M2.5",      "minimax.minimax-m2.5"),
]

if __name__ == "__main__":
    print(f"{len(MODELS)} models under test:")
    for name, slug in MODELS:
        print(f"  {name:18s} -> {slug}")