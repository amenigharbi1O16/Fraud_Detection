SEED = 42
TARGET = "Class"
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
DAY_SECONDS = 86_400
DAY_BOUNDARY_S = DAY_SECONDS   # 24-hour cut: day 1 = train, day 2 = test
