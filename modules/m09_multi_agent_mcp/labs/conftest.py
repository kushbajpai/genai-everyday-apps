# The sample repository is a *fixture* for the bug-triage swarm, with its own pytest.ini.
# Keep the course-level `pytest modules/...` run from collecting it as part of this module.
collect_ignore = ["sample_repo"]
