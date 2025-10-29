import os
import modules.EvaluationModule as evmd

# Конфигурация 
TEST_CSV = "data/processed/test_local/test.csv"
TEST_DIR = "data/processed/test_local/images"
MODEL_DIRS = ["models", "models_augmented"]
BATCH_SIZE = 32

# Путь к корню проекта
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_PATH = os.path.join(PROJECT_ROOT,"metrics/evaluation_results.csv")

# Запуск
evaluation = evmd.EvaluationModule(TEST_CSV, TEST_DIR, BATCH_SIZE, MODEL_DIRS, RESULTS_PATH)
evaluation.run_evaluation()

