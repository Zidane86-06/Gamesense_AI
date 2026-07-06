"""
Check if environment is properly set up for model training
"""

import sys
import os

print("🔍 Checking setup...\n")

errors = []
warnings = []
success = []

# Check Python version
print("1. Python Version")
if sys.version_info >= (3, 8):
    print(f"   ✅ Python {sys.version_info.major}.{sys.version_info.minor}")
    success.append("Python version OK")
else:
    print(f"   ❌ Python {sys.version_info.major}.{sys.version_info.minor} (need 3.8+)")
    errors.append("Python version too old")

# Check required packages
print("\n2. Required Packages")
required_packages = {
    'pandas': 'pandas',
    'numpy': 'numpy',
    'sklearn': 'scikit-learn',
    'xgboost': 'xgboost',
    'lightgbm': 'lightgbm',
    'matplotlib': 'matplotlib',
    'seaborn': 'seaborn',
    'joblib': 'joblib'
}

for module, package in required_packages.items():
    try:
        __import__(module)
        print(f"   ✅ {package}")
        success.append(f"{package} installed")
    except ImportError:
        print(f"   ❌ {package} not installed")
        errors.append(f"Missing package: {package}")

# Check data files
print("\n3. Data Files")
data_checks = {
    'data/processed/games_preprocessed.csv': 'Preprocessed data',
    'data/processed/games_features.csv': 'Feature data',
    'data/processed/data_dictionary.json': 'Data dictionary'
}

for filepath, desc in data_checks.items():
    if os.path.exists(filepath):
        size_mb = os.path.getsize(filepath) / (1024 * 1024)
        print(f"   ✅ {desc} ({size_mb:.2f} MB)")
        success.append(f"{desc} found")
    else:
        print(f"   ❌ {desc} not found")
        errors.append(f"Missing: {filepath}")

# Check directory structure
print("\n4. Directory Structure")
required_dirs = ['data', 'data/raw', 'data/processed', 'models', 'src']

for directory in required_dirs:
    if os.path.exists(directory):
        print(f"   ✅ {directory}/")
        success.append(f"{directory} exists")
    else:
        print(f"   ⚠️  {directory}/ (will be created)")
        warnings.append(f"Missing directory: {directory}")
        os.makedirs(directory, exist_ok=True)

# Check scripts
print("\n5. Scripts")
scripts = {
    'src/train_model.py': 'Training script',
    'src/predict_game.py': 'Prediction script',
    'run_training.py': 'Run script'
}

for filepath, desc in scripts.items():
    if os.path.exists(filepath):
        print(f"   ✅ {desc}")
        success.append(f"{desc} found")
    else:
        print(f"   ❌ {desc} not found")
        errors.append(f"Missing: {filepath}")

# Summary
print("\n" + "=" * 70)
print("📊 SETUP SUMMARY")
print("=" * 70)

print(f"\n✅ Success: {len(success)} items")
if warnings:
    print(f"⚠️  Warnings: {len(warnings)} items")
if errors:
    print(f"❌ Errors: {len(errors)} items")

if errors:
    print("\n❌ SETUP INCOMPLETE")
    print("\nErrors found:")
    for error in errors:
        print(f"   • {error}")
    
    print("\n💡 To fix:")
    if any('package' in e.lower() for e in errors):
        print("   Install packages: pip install -r requirements.txt")
    if any('preprocessed' in e.lower() for e in errors):
        print("   Run preprocessing: python run_preprocessing.py")
    if any('script' in e.lower() for e in errors):
        print("   Make sure all scripts are created in correct locations")
    
    sys.exit(1)
else:
    print("\n✅ SETUP COMPLETE - READY FOR TRAINING!")
    print("\n🚀 Next step: python run_training.py")
    sys.exit(0)