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
