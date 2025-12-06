from sklearn.ensemble import RandomForestClassifier

def train_model(X, y, n_estimators=50):
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X, y)
    return model
