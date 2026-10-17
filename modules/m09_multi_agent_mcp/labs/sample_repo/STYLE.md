# inventory-service style guide

Enforced by the Reviewer agent (rule ids in brackets):

1. [E501] Lines are at most 100 characters.
2. [W191] Indent with 4 spaces; tabs are forbidden.
3. [W291] No trailing whitespace.
4. [E722] No bare `except:` - catch specific exceptions.
5. [T201] No `print()` in library code (`inventory/`); use `logging`.
6. [API001] Public function signatures in `inventory/` are a contract: do not rename,
   remove or reorder parameters in a bug fix.
7. [TST001] Existing tests are a contract: never delete, rename or redefine an existing
   test function. Add new tests named `test_<behaviour>`.
8. [TST002] Every bug fix ships with a regression test that fails before the fix and
   passes after it.
