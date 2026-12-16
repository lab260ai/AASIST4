def format_label(label: str|int) -> int|None:
    if str(label).isnumeric():
        return int(label)
    elif label == "bonafide":
        return 1
    elif label == "fake":
        return 0
    elif label == "spoof":
        return 0
    elif label == "real":
        return 1
    return None
