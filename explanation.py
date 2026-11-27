def generate_explanation(
    prediction,
    probability,
    flow_length
):
    """
    Generate a human-readable explanation
    for the ML prediction.
    """

    reasons = []

    probability = float(probability)
    flow_length = int(flow_length)

    # --------------------------------------------------------
    # BENIGN
    # --------------------------------------------------------

    if prediction.upper() != "DDOS":

        return {
            "title": "Normal Traffic",

            "summary": (
                "The model classified this flow as benign."
            ),

            "reasons": [
                (
                    "The observed traffic pattern "
                    "did not cross the model's "
                    "DDoS decision threshold."
                )
            ]
        }

    # --------------------------------------------------------
    # MODEL CONFIDENCE
    # --------------------------------------------------------

    if probability >= 0.90:

        reasons.append(
            "Very high model confidence in the DDoS classification."
        )

    elif probability >= 0.75:

        reasons.append(
            "High model confidence in the DDoS classification."
        )

    else:

        reasons.append(
            "The traffic pattern crossed the model's DDoS decision threshold."
        )

    # --------------------------------------------------------
    # FLOW LENGTH
    # --------------------------------------------------------

    if flow_length <= 2:

        reasons.append(
            "The flow contains very few packets "
            "and was evaluated as a short flow."
        )

    elif flow_length <= 4:

        reasons.append(
            "The flow contains a short packet sequence "
            "and was evaluated as a medium-length flow."
        )

    elif flow_length <= 9:

        reasons.append(
            "The flow contains multiple packets "
            "and was evaluated using the LUCID CNN."
        )

    else:

        reasons.append(
            "The flow reached the 10-packet analysis stage."
        )

    # --------------------------------------------------------
    # FINAL EXPLANATION
    # --------------------------------------------------------

    return {
        "title": "Possible DDoS Traffic",

        "summary": (
            "The model identified a traffic pattern "
            "that resembles DDoS activity."
        ),

        "reasons": reasons
    }