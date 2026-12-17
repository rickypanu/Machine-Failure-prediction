FEATURES = {
    "air_temp": "Air temperature [K]",
    "process_temp": "Process temperature [K]",
    "rpm": "Rotational speed [rpm]",
    "torque": "Torque [Nm]",
    "tool_wear": "Tool wear [min]",
    "type": "Type",
}
NUMERIC = [k for k in FEATURES if k != "type"]
TARGET = "Machine failure"


def add_features(X):
    X = X.copy()
    X["power"] = X["torque"] * X["rpm"] * 2 * 3.14159 / 60
    X["temp_diff"] = X["process_temp"] - X["air_temp"]
    X["strain"] = X["torque"] * X["tool_wear"]
    return X

ENGINEERED = ["power", "temp_diff", "strain"]