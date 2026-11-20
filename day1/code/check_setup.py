# Day 1: check that your computer is ready.
#
# Run this first:   python check_setup.py

import sys

print("1. Python version")
print("   You have:", sys.version.split()[0])
print("   You need: 3.10, 3.11 or 3.12")
print()

print("2. Virtual environment")
if sys.prefix != sys.base_prefix:
    print("   OK - it is switched on")
else:
    print("   PROBLEM - it is NOT switched on.")
    print("   Run:  source .venv/bin/activate     (Mac/Linux)")
    print("   Run:  .venv\\Scripts\\activate       (Windows)")
print()

print("3. Libraries")
for name in ["torch", "transformers", "huggingface_hub"]:
    try:
        __import__(name)
        print("   OK      ", name)
    except ImportError:
        print("   MISSING ", name, "- run: pip install -r requirements.txt")
print()

print("If everything above is OK, run:  python run_model.py")
