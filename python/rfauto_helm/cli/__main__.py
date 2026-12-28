"""Allow `python -m rfauto_helm.cli` invocation when console script is absent."""

from __future__ import annotations

from rfauto_helm.cli import main

raise SystemExit(main())
