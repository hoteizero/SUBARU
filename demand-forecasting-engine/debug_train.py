import traceback
import sys
import src.train_model

try:
    src.train_model.train_tft()
except Exception:
    print(traceback.format_exc())
    sys.exit(1)
