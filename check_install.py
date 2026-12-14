import importlib

packages = ["pandas", "numpy", "openpyxl", "yaml", "sklearn", "lightgbm",
            "xgboost", "catboost", "doubleml", "mapie", "matplotlib",
            "fastapi", "uvicorn", "pydantic", "joblib", "pytest"]

for name in packages:
    try:
        module = importlib.import_module(name)
        print(f"OK      {name:12s} {getattr(module, '__version__', '')}")
    except Exception as error:
        print(f"FAILED  {name:12s} {error}")