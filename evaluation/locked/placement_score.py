"""Score an observed placement using the native one-second contact-free window."""

SCORE_VERSION = "protected-released-placement-v1"


def placement_success(frame, return_required):
    chain = all(frame[name] for name in ("grasped", "lifted", "transported", "released"))
    return bool(
        chain
        and frame["seated"]
        and frame["native_stable_at_end"]
        and frame["protected_intact"]
        and (not return_required or frame["returned"])
    )
