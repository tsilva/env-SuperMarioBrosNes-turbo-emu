#!/usr/bin/env python3
"""Use the pinned benchmark gateway with Hugging Face's verify action."""

import runpy
import sys


def _without_verify_authorization(response):
    """Keep the verify URL for the gateway to validate using its own credential."""
    if not isinstance(response, dict) or not isinstance(response.get("objects"), list):
        return response
    objects = []
    for row in response["objects"]:
        actions = row.get("actions") if isinstance(row, dict) else None
        verify = actions.get("verify") if isinstance(actions, dict) else None
        headers = verify.get("header") if isinstance(verify, dict) else None
        if (
            isinstance(headers, dict)
            and len(headers) == 1
            and all(key.lower() == "authorization" for key in headers)
        ):
            row = {**row, "actions": {**actions, "verify": {**verify, "header": {}}}}
        objects.append(row)
    return {**response, "objects": objects}


def main():
    broker = sys.argv.pop(1)
    sys.path.insert(0, broker)
    from infisical_token_broker.hf_lfs import Transfers

    register = Transfers.register

    def register_without_echoed_credentials(self, requested, response):
        return register(self, requested, _without_verify_authorization(response))

    Transfers.register = register_without_echoed_credentials
    runpy.run_path(broker, run_name="__main__")


if __name__ == "__main__":
    main()
