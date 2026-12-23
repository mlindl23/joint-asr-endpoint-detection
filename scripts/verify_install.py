import sys


def check_import(module_name, import_name=None):
    if import_name is None:
        import_name = module_name
    try:
        __import__(import_name)
        print(f"✅ {module_name} installed")
        return True
    except ImportError:
        print(f"❌ {module_name} NOT installed")
        return False


required_packages = {
    "espnet": "espnet",
    "espnet_model_zoo": "espnet_model_zoo",
    "torch": "torch",
    "torchaudio": "torchaudio",
    "pytorch-lightning": "pytorch_lightning",
    "hydra-core": "hydra",
    "omegaconf": "omegaconf",
    "librosa": "librosa",
    "soundfile": "soundfile",
    "pydub": "pydub",
    "editdistance": "editdistance",
    "tqdm": "tqdm",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "tabulate": "tabulate",
    "datasets": "datasets",
    "huggingface_hub": "huggingface_hub",
    "s3prl": "s3prl",
}

print("Checking installation...")
all_passed = True
for pkg, imp in required_packages.items():
    if not check_import(pkg, imp):
        all_passed = False

if all_passed:
    print("\n🎉 모든 패키지가 정상적으로 설치되었습니다!")
else:
    print(
        "\n⚠️ 일부 패키지가 누락되었습니다. 'pip install -r requirements.txt'를 다시 실행해주세요."
    )
    sys.exit(1)
