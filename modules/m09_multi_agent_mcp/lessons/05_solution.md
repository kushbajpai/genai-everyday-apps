# Benchmark Solution: SoftwareBugTriager and Its Test Harness

This lesson walks through the reference implementation in `src/m09_multi_agent_mcp/triage/` and the pytest harness in `tests/test_triage_swarm.py`. As in Lesson 2, every block is the real code. Read it with the rubric from Lesson 4 open: each section points out which "Production-Ready" cell it satisfies.

## Solution Architecture Overview

```text
triage/
  models.py      payload + LLM-output schemas, SwarmEnvelope, SwarmOutcome
  traceparse.py  parse_traceback, is_third_party, map_to_repo_path, innermost_repo_frame
  agents.py      TriageAgent, CodeAnalysisAgent, PatchAgent, ReviewerAgent, apply_edits
  review.py      style_findings, api_findings, check_test_contract, run_tests_in_sandbox
  supervisor.py  ROUTES, EXPECTED_OUTPUT, fingerprint, SwarmLimits, SwarmSupervisor

labs/lab05_bug_triage_swarm.py   live MCP stdio session -> RawClientToolCaller -> agents -> supervisor
offline.py                        scripted Claude: rev 1 violates E501, rev 2 is clean
```

The control flow in one sentence: **the supervisor owns the loop and the guards, agents own one transformation each, MCP owns repository access, and the reviewer's gates are mechanical.** The LLM appears in three places (triage severity, root-cause hypothesis, patch draft), and in none of them does it decide control flow or supply a fact that code can compute.

## Typed Swarm Payloads

```python
class IssueReport(_Frozen):
    kind: Literal["issue_report"] = "issue_report"
    issue_id: str
    source: Literal["github", "jira"]
    title: str
    body: str
    labels: list[str] = Field(default_factory=list)


class TriageResult(_Frozen):
    kind: Literal["triage_result"] = "triage_result"
    issue_id: str
    exception_type: str
    exception_message: str
    frames: list[StackFrame]
    suspect: StackFrame
    severity: Literal["sev1", "sev2", "sev3", "sev4"]
    summary: str


class AnalysisResult(_Frozen):
    kind: Literal["analysis_result"] = "analysis_result"
    issue_id: str
    file_path: str
    line: int
    function: str
    snippet: str
    file_sha256: str
    test_file_path: str
    related_tests: list[str]
    root_cause: str
    confidence: float
    exception_type: str


class PatchProposal(_Frozen):
    kind: Literal["patch_proposal"] = "patch_proposal"
    issue_id: str
    revision: int = Field(ge=1)
    file_path: str
    original_sha256: str
    edits: list[TextEdit]
    new_content: str
    test_file_path: str
    test_code: str
    new_test_content: str
    rationale: str


class ReviewVerdict(_Frozen):
    kind: Literal["review_verdict"] = "review_verdict"
    issue_id: str
    revision: int
    approved: bool
    findings: list[ReviewFinding]
    tests_before_fix: str = Field(description="'failed' is what we want for the new regression test")
    tests_after_fix: str = Field(description="'passed' is required for approval")


class RevisionRequest(_Frozen):
    kind: Literal["revision_request"] = "revision_request"
    issue_id: str
    analysis: AnalysisResult
    previous: PatchProposal
    verdict: ReviewVerdict


SwarmPayload = Annotated[
    IssueReport | TriageResult | AnalysisResult | PatchProposal | ReviewVerdict | RevisionRequest,
    Field(discriminator="kind"),
]


class SwarmEnvelope(_Frozen):
    message_id: str
    correlation_id: str
    hop: int = Field(ge=0)
    sender: SwarmRole
    recipient: SwarmRole
    payload: SwarmPayload


SwarmStatus = Literal["approved", "rejected", "deadlock", "timeout", "failed"]


class SwarmOutcome(BaseModel):
    status: SwarmStatus
    reason: str
    issue_id: str
    hops: int
    revisions: int
    patch: PatchProposal | None = None
    verdicts: list[ReviewVerdict] = Field(default_factory=list)
    transcript: list[SwarmEnvelope] = Field(default_factory=list)
```

The payload set mirrors the routing table: one payload kind per edge. Note `RevisionRequest`. Instead of letting the Patch Agent keep conversational memory of its previous attempt, the supervisor **constructs a self-contained message** carrying the analysis, the rejected proposal and the verdict. The Patch Agent stays stateless, so any replica can handle a revision and the transcript fully explains why revision 2 looks the way it does.

The LLM-facing schemas are deliberately smaller:

```python
class TriageAssessment(BaseModel):
    severity: Literal["sev1", "sev2", "sev3", "sev4"]
    summary: str = Field(description="One sentence: user-visible impact and trigger.")


class RootCauseHypothesis(BaseModel):
    root_cause: str = Field(description="Two sentences max: why the failing line fails for this input.")
    confidence: float = Field(ge=0, le=1)


class PatchDraft(BaseModel):
    edits: list[TextEdit] = Field(min_length=1, description="Minimal search/replace edits to the source file.")
    test_code: str = Field(description="New pytest test function(s) to APPEND to the test file.")
    rationale: str
```

`PatchDraft` contains *edits* and *test code*, not file contents, paths or hashes. `PatchProposal` adds those, computed by the Patch Agent. Smaller output schemas mean fewer output tokens ($20/M on `claude-opus-5-5`) and fewer ways for the model to be wrong.

## Deterministic Traceback Parsing and Path Mapping

```python
def parse_traceback(text: str) -> ParsedTraceback:
    """Parse the LAST traceback in ``text`` (chained exceptions print the root cause last)."""
    lines = text.replace("\r\n", "\n").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().startswith("Traceback (most recent call last)")]
    if not starts:
        raise TracebackNotFoundError("no 'Traceback (most recent call last):' header found")
    block = lines[starts[-1] + 1 :]
    frames: list[StackFrame] = []
    exc_type = exc_msg = None
    i = 0
    while i < len(block):
        match = _FRAME.match(block[i])
        if match:
            code = None
            if i + 1 < len(block) and not _FRAME.match(block[i + 1]) and block[i + 1].startswith("    "):
                code = block[i + 1].strip()
                i += 1
            frames.append(StackFrame(file=match["file"], line=int(match["line"]), function=match["func"], code=code))
        elif frames:
            stripped = block[i].strip()
            exc = _EXCEPTION.match(stripped)
            if exc and not stripped.startswith(("^", "~")):
                exc_type, exc_msg = exc["type"], exc["msg"].strip()
                break
        i += 1
    if not frames or exc_type is None:
        raise TracebackNotFoundError("traceback has no frames or no final exception line")
    return ParsedTraceback(frames=frames, exception_type=exc_type, exception_message=exc_msg or "")
```

Two details matter. First, `starts[-1]`: with chained exceptions Python prints the *original* exception first and the one that actually escaped last, so we parse the last block. Second, the exception-line regex ignores caret lines (`^^^^`), which Python 3.11+ prints under the failing expression.

Mapping a production path onto the repo:

```python
def map_to_repo_path(reported: str, repo_files: Iterable[str]) -> str | None:
    """Map a path from someone else's machine (``/srv/app/inventory/x.py``) onto the repo.

    Chooses the repo file sharing the LONGEST path suffix with the reported path; ties
    are ambiguous and return ``None`` rather than guessing.
    """
    reported_parts = PurePosixPath(reported.replace("\\", "/")).parts
    best: list[str] = []
    best_len = 0
    for candidate in repo_files:
        parts = PurePosixPath(candidate).parts
        n = 0
        while n < min(len(parts), len(reported_parts)) and parts[-1 - n] == reported_parts[-1 - n]:
            n += 1
        if n > best_len:
            best, best_len = [candidate], n
        elif n == best_len and n > 0:
            best.append(candidate)
    return best[0] if best_len > 0 and len(best) == 1 else None
```

Longest common *path-component* suffix: `/srv/app/inventory/pricing.py` shares `inventory/pricing.py` (2 components) with the repo file. When two candidates tie (`a/utils.py` and `b/utils.py` both share 1 component with `/x/utils.py`), the function returns `None` rather than picking the first. A wrong file is far more expensive than "I couldn't locate it": the whole downstream pipeline would confidently patch the wrong code. `innermost_repo_frame` then walks frames from the innermost outwards, skipping library frames and frames that don't map, which is how the `dashboard/views.py` frame is skipped.

## The Four Specialist Agents

**Triage** parses deterministically and asks the model only for judgement:

```python
class TriageAgent:
    role = SwarmRole.TRIAGE

    def __init__(self, llm: StructuredLLM | None = None) -> None:
        self._llm = llm

    def handle(self, payload: IssueReport) -> TriageResult:
        try:
            parsed = parse_traceback(payload.body)
        except TracebackNotFoundError as exc:
            raise AgentError(f"issue {payload.issue_id} has no usable stack trace: {exc}") from exc
        in_house = [frame for frame in parsed.frames if not is_third_party(frame)]
        if not in_house:
            raise AgentError("every frame is third-party; escalate to the dependency owner")
        suspect = in_house[-1]
        if self._llm is not None:
            assessment = self._llm.generate(
                agent=self.role.value,
                system=TRIAGE_SYSTEM,
                prompt=(
                    f"<issue title={json.dumps(payload.title)} labels={json.dumps(payload.labels)}>\n{payload.body}\n</issue>\n"
                    f"<parsed>{parsed.exception_type}: {parsed.exception_message} at {suspect.file}:{suspect.line}</parsed>"
                ),
                schema=TriageAssessment,
            )
            severity, summary = assessment.severity, assessment.summary
        else:  # deterministic fallback: labels decide, title summarises
            severity = next((_LABEL_SEVERITY[l.lower()] for l in payload.labels if l.lower() in _LABEL_SEVERITY), "sev3")
            summary = f"{payload.title} ({parsed.exception_type} in {suspect.function})"
        return TriageResult(
            issue_id=payload.issue_id,
            exception_type=parsed.exception_type,
            exception_message=parsed.exception_message,
            frames=parsed.frames,
            suspect=suspect,
            severity=severity,
            summary=summary,
        )
```

With `llm=None` the agent still works, using labels for severity. A degraded mode that needs no model is valuable when the API is down and you still want issues routed.

**Code Analysis** is where MCP earns its keep. Every repository access is a tool call:

```python
class CodeAnalysisAgent:
    role = SwarmRole.CODE_ANALYSIS

    def __init__(self, llm: StructuredLLM, tools: ToolCaller) -> None:
        self._llm = llm
        self._tools = tools

    def _locate_line(self, lines: list[str], frame: StackFrame) -> tuple[int, float]:
        """Trust the reported line only if its code matches; otherwise re-find it (version skew)."""
        if frame.code is None:
            return frame.line, 0.6
        if 1 <= frame.line <= len(lines) and lines[frame.line - 1].strip() == frame.code:
            return frame.line, 1.0
        hits = [i for i, text in enumerate(lines, start=1) if text.strip() == frame.code]
        if len(hits) == 1:
            logger.warning("line drift: %s reported at %d, found at %d", frame.file, frame.line, hits[0])
            return hits[0], 0.8
        raise AgentError(f"code at {frame.file}:{frame.line} does not match the deployed source; check the release")

    def handle(self, payload: TriageResult) -> AnalysisResult:
        try:
            files = list(self._tools.call_tool("list_repo_files", {"glob": "**/*.py"})["files"])
            located = innermost_repo_frame(payload.frames, files)
            if located is None:
                raise AgentError("no stack frame maps onto a file in this repository")
            frame, path = located
            content = _read_whole_file(self._tools, path)
            lines = content.splitlines()
            line, line_confidence = self._locate_line(lines, frame)
            snippet = str(
                self._tools.call_tool(
                    "read_repo_file", {"path": path, "start_line": max(1, line - 6), "end_line": min(len(lines), line + 3)}
                )["numbered"]
            )
            func = enclosing_function(content, line)
            function_name = func[0] if func else frame.function
            hits = self._tools.call_tool("search_repo", {"pattern": function_name, "glob": "tests/**/*.py"})["matches"]
        except ToolCallError as exc:
            raise AgentError(f"MCP tool call failed during analysis: {exc}") from exc
        related = sorted({str(hit["path"]) for hit in hits})
        module = Path(path).stem
        preferred = f"tests/test_{module}.py"
        test_file = preferred if preferred in files else (related[0] if related else preferred)

        function_source = "\n".join(lines[func[1] - 1 : func[2]]) if func else snippet
        hypothesis = self._llm.generate(
            agent=self.role.value,
            system=ANALYSIS_SYSTEM,
            prompt=(
                f"<exception>{payload.exception_type}: {payload.exception_message}</exception>\n"
                f"<failing_line file={json.dumps(path)} line=\"{line}\">{lines[line - 1].strip()}</failing_line>\n"
                f"<function>\n{function_source}\n</function>"
            ),
            schema=RootCauseHypothesis,
        )
        return AnalysisResult(
            issue_id=payload.issue_id,
            file_path=path,
            line=line,
            function=function_name,
            snippet=snippet,
            file_sha256=sha256_text(content),
            test_file_path=test_file,
            related_tests=related,
            root_cause=hypothesis.root_cause,
            confidence=round(min(hypothesis.confidence, line_confidence), 2),
            exception_type=payload.exception_type,
        )
```

- **Line verification** (`_locate_line`): stack traces come from *deployed* code, which can lag `main`. If line 30 no longer holds `return round(sum(totals) / len(totals), 2)`, the agent looks for a unique exact match elsewhere (confidence 0.8). If there isn't one, it fails loudly instead of analysing the wrong line.
- **Three MCP tools, narrowly used:** `list_repo_files` for mapping, `read_repo_file` for the content and a numbered snippet, and `search_repo` scoped to `tests/**/*.py` to find related tests.
- **AST for the enclosing function** (`enclosing_function`), because regex over Python source breaks on decorators and nested functions.
- **Confidence is `min(model, verification)`.** The model can't be more confident than the evidence.
- **`ToolCallError` → `AgentError`.** An MCP tool error (path denied, file missing) becomes a typed agent failure with context, which the supervisor turns into a `failed` outcome.

**Patch** converts LLM edits into a verified proposal:

```python
def apply_edits(content: str, edits: list[TextEdit]) -> str:
    """Apply search/replace edits; every ``old`` must match exactly once (no fuzzy matching)."""
    for index, edit in enumerate(edits, start=1):
        count = content.count(edit.old)
        if count != 1:
            raise AgentError(f"edit {index}: `old` text found {count} times (must be exactly once)")
        content = content.replace(edit.old, edit.new, 1)
    return content
```

Exact-once matching is the whole safety story of search/replace editing. Zero matches means the model misremembered the code; two or more means the edit is ambiguous. Both are retried with the error fed back:

```python
class PatchAgent:
    role = SwarmRole.PATCH

    def __init__(self, llm: StructuredLLM, tools: ToolCaller, *, max_edit_attempts: int = 2) -> None:
        self._llm = llm
        self._tools = tools
        self._max_edit_attempts = max_edit_attempts

    def handle(self, payload: AnalysisResult | RevisionRequest) -> PatchProposal:
        if isinstance(payload, RevisionRequest):
            analysis, revision = payload.analysis, payload.previous.revision + 1
            feedback = "\n".join(
                f"- [{f.rule}] {f.path or ''}:{f.line or ''} {f.message}" for f in payload.verdict.findings
            )
            previous = (
                f"\n<previous_attempt revision=\"{payload.previous.revision}\">\n"
                f"{json.dumps([e.model_dump() for e in payload.previous.edits])}\n"
                f"<test_code>\n{payload.previous.test_code}\n</test_code>\n</previous_attempt>\n"
                f"<review_findings>\n{feedback}\n</review_findings>\nAddress EVERY finding."
            )
        else:
            analysis, revision, previous = payload, 1, ""
        try:
            content = _read_whole_file(self._tools, analysis.file_path)
            try:
                test_content = _read_whole_file(self._tools, analysis.test_file_path)
            except ToolCallError:
                test_content = ""  # the test file does not exist yet
            try:
                style_guide = _read_whole_file(self._tools, "STYLE.md")
            except ToolCallError:
                style_guide = "(no style guide)"
        except ToolCallError as exc:
            raise AgentError(f"MCP tool call failed while preparing the patch: {exc}") from exc
        if sha256_text(content) != analysis.file_sha256:
            raise AgentError(f"{analysis.file_path} changed since analysis; re-run triage")

        prompt = (
            f"<style_guide>\n{style_guide}\n</style_guide>\n"
            f"<root_cause>{analysis.root_cause}</root_cause>\n"
            f"<file path={json.dumps(analysis.file_path)} failing_line=\"{analysis.line}\">\n{content}\n</file>\n"
            f"<test_file path={json.dumps(analysis.test_file_path)}>\n{test_content}\n</test_file>{previous}"
        )
        error_note = ""
        for attempt in range(1, self._max_edit_attempts + 1):
            draft = self._llm.generate(agent=self.role.value, system=PATCH_SYSTEM, prompt=prompt + error_note, schema=PatchDraft)
            try:
                new_content = apply_edits(content, draft.edits)
            except AgentError as exc:
                logger.warning("patch attempt %d could not be applied: %s", attempt, exc)
                error_note = f"\n<edit_error>{exc}</edit_error>\nReturn edits whose `old` text matches the file exactly once."
                continue
            if new_content == content:
                error_note = "\n<edit_error>The edits did not change the file.</edit_error>"
                continue
            test_code = draft.test_code.strip("\n") + "\n"
            new_test_content = (test_content.rstrip("\n") + "\n\n\n" + test_code) if test_content.strip() else test_code
            return PatchProposal(
                issue_id=analysis.issue_id,
                revision=revision,
                file_path=analysis.file_path,
                original_sha256=analysis.file_sha256,
                edits=draft.edits,
                new_content=new_content,
                test_file_path=analysis.test_file_path,
                test_code=test_code,
                new_test_content=new_test_content,
                rationale=draft.rationale,
            )
        raise AgentError(f"could not produce an applicable patch in {self._max_edit_attempts} attempts")
```

Before calling the model, the agent re-reads the file via MCP and compares its SHA-256 with the analysis. If someone pushed a change in between, the agent refuses rather than producing a patch against stale content. The style guide is fetched from the repo (`STYLE.md`) through the same MCP tool, so the model is told the rules the reviewer will enforce. On a revision, the prompt includes the previous edits, the previous test code and every finding as `[RULE] path:line message`, followed by "Address EVERY finding."

**Reviewer**, the mechanical gatekeeper:

```python
class ReviewerAgent:
    """Mechanical gatekeeper: style on changed lines, API + test contracts, red/green test run."""

    role = SwarmRole.REVIEWER

    def __init__(self, tools: ToolCaller, repo_root: Path | None, *, run_tests: bool = True, test_timeout_s: float = 60.0) -> None:
        if run_tests and repo_root is None:
            raise ValueError("run_tests=True needs a local repo_root to build the sandbox from")
        self._tools = tools
        self._repo_root = repo_root
        self._run_tests = run_tests
        self._test_timeout_s = test_timeout_s

    def handle(self, payload: PatchProposal) -> ReviewVerdict:
        findings: list[ReviewFinding] = []
        try:
            original = _read_whole_file(self._tools, payload.file_path)
            try:
                original_tests = _read_whole_file(self._tools, payload.test_file_path)
            except ToolCallError:
                original_tests = ""
        except ToolCallError as exc:
            raise AgentError(f"reviewer could not read sources over MCP: {exc}") from exc

        if sha256_text(original) != payload.original_sha256:
            findings.append(ReviewFinding(rule="STALE", severity="error", message="patch was written against an older file"))

        is_library = not payload.file_path.startswith("tests/")
        changed = changed_line_numbers(original, payload.new_content)
        findings += [
            f for f in style_findings(payload.file_path, payload.new_content, library_code=is_library)
            if f.line is None or f.line in changed or f.rule == "E999"
        ]
        changed_tests = changed_line_numbers(original_tests, payload.new_test_content)
        findings += [
            f for f in style_findings(payload.test_file_path, payload.new_test_content, library_code=False)
            if f.line is None or f.line in changed_tests or f.rule == "E999"
        ]
        if not any(f.rule == "E999" for f in findings):
            findings += api_findings(payload.file_path, original, payload.new_content)
            findings += check_test_contract(payload.test_file_path, original_tests, payload.test_code, payload.new_test_content)

        before = after = "skipped"
        if self._run_tests and self._repo_root is not None and not any(f.severity == "error" for f in findings):
            red = run_tests_in_sandbox(
                self._repo_root, {payload.test_file_path: payload.new_test_content}, timeout_s=self._test_timeout_s
            )
            green = run_tests_in_sandbox(
                self._repo_root,
                {payload.file_path: payload.new_content, payload.test_file_path: payload.new_test_content},
                timeout_s=self._test_timeout_s,
            )
            before, after = red.outcome, green.outcome
            if red.outcome == "passed":
                findings.append(
                    ReviewFinding(rule="TST002", severity="error", message="new test passes on the unpatched code; it does not reproduce the bug")
                )
            if green.outcome != "passed":
                findings.append(
                    ReviewFinding(rule="TEST", severity="error", message=f"test suite {green.outcome} with the patch: {green.tail}")
                )
        approved = not any(f.severity == "error" for f in findings)
        return ReviewVerdict(
            issue_id=payload.issue_id,
            revision=payload.revision,
            approved=approved,
            findings=findings,
            tests_before_fix=before,
            tests_after_fix=after,
        )
```

Order of operations matters for cost: cheap static checks first, and the two sandbox test runs only if nothing has failed so far (`test_reviewer_blocks_signature_change` asserts `tests_after_fix == "skipped"`). Style findings are filtered to **changed lines** using `changed_line_numbers`, a `difflib.SequenceMatcher` over lines, so existing debt in the file doesn't block the fix.

## Mechanical Review Gates

Style rules use the AST where possible:

```python
def style_findings(path: str, source: str, *, library_code: bool) -> list[ReviewFinding]:
    """STYLE.md rules E501/W191/W291/E722/T201 plus a syntax check."""
    findings: list[ReviewFinding] = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [ReviewFinding(rule="E999", severity="error", message=f"syntax error: {exc.msg}", path=path, line=exc.lineno)]
    for number, line in enumerate(source.splitlines(), start=1):
        if len(line) > MAX_LINE_LENGTH:
            findings.append(
                ReviewFinding(rule="E501", severity="error", message=f"line is {len(line)} > {MAX_LINE_LENGTH} chars", path=path, line=number)
            )
        if "\t" in line[: len(line) - len(line.lstrip())]:
            findings.append(ReviewFinding(rule="W191", severity="error", message="tab indentation", path=path, line=number))
        if line != line.rstrip():
            findings.append(ReviewFinding(rule="W291", severity="error", message="trailing whitespace", path=path, line=number))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            findings.append(ReviewFinding(rule="E722", severity="error", message="bare except", path=path, line=node.lineno))
        if (
            library_code
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            findings.append(ReviewFinding(rule="T201", severity="error", message="print() in library code", path=path, line=node.lineno))
    return findings
```

API stability compares public signatures before and after:

```python
def api_findings(path: str, original: str, patched: str) -> list[ReviewFinding]:
    """API001: a bug fix must not remove or change public signatures."""
    before, after = public_signatures(original), public_signatures(patched)
    findings: list[ReviewFinding] = []
    for name, signature in before.items():
        if name not in after:
            findings.append(ReviewFinding(rule="API001", severity="error", message=f"public function {name} was removed", path=path))
        elif after[name] != signature:
            findings.append(
                ReviewFinding(rule="API001", severity="error", message=f"signature changed: {signature} -> {after[name]}", path=path)
            )
    return findings
```

The test contract:

```python
def check_test_contract(path: str, original: str, new_test_code: str, combined: str) -> list[ReviewFinding]:
    """TST001: existing tests unchanged and not shadowed; TST002: at least one new test."""
    findings: list[ReviewFinding] = []
    existing = collect_test_names(original) if original else []
    try:
        added = collect_test_names(new_test_code)
    except SyntaxError as exc:
        return [ReviewFinding(rule="E999", severity="error", message=f"test code syntax error: {exc.msg}", path=path)]
    if not added:
        findings.append(ReviewFinding(rule="TST002", severity="error", message="no new test_* function was added", path=path))
    for name in sorted(set(existing) & set(added)):
        findings.append(
            ReviewFinding(rule="TST001", severity="error", message=f"new code redefines existing test {name}", path=path)
        )
    combined_names = collect_test_names(combined)
    duplicates = sorted({n for n in combined_names if combined_names.count(n) > 1})
    for name in duplicates:
        if name not in existing or name not in added:
            findings.append(ReviewFinding(rule="TST001", severity="error", message=f"duplicate test name {name}", path=path))
    if original:
        before = {n: s for n, s in public_signatures(original).items() if n.startswith("test_")}
        after = {n: s for n, s in public_signatures(combined).items() if n.startswith("test_")}
        for name, signature in before.items():
            if after.get(name) != signature:
                findings.append(
                    ReviewFinding(rule="TST001", severity="error", message=f"existing test signature changed: {signature}", path=path)
                )
    return findings
```

`TST001` catches the subtle failure where a new test reuses an existing name: Python silently keeps the *last* definition, so the original test stops running. The suite stays green while coverage quietly drops. That's precisely the kind of change an LLM makes when asked to "add a test for the empty case" next to `test_average_order_value_two_orders`.

The red/green sandbox:

```python
def run_tests_in_sandbox(
    repo_root: Path,
    overrides: Mapping[str, str],
    *,
    test_selector: str | None = None,
    timeout_s: float = 60.0,
) -> SandboxRun:
    """Copy the repo to a temp dir, apply ``overrides`` (relative path -> content), run pytest.

    The real repository is never modified.  The child gets a minimal environment so the
    parent's ``PYTEST_ADDOPTS``/``PYTHONPATH`` cannot leak in.
    """
    with tempfile.TemporaryDirectory(prefix="m09-review-") as tmp:
        sandbox = Path(tmp) / "repo"
        shutil.copytree(repo_root, sandbox, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"))
        for rel, content in overrides.items():
            target = (sandbox / rel).resolve()
            if not target.is_relative_to(sandbox.resolve()):
                return SandboxRun(outcome="error", tail=f"refusing to write outside sandbox: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"]
        if test_selector:
            cmd.append(test_selector)
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "TMPDIR"}}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(cmd, cwd=sandbox, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return SandboxRun(outcome="timeout", tail=f"pytest exceeded {timeout_s:.0f}s")
        lines = (proc.stdout + proc.stderr).strip().splitlines()
        tail = lines[-1] if lines else ""
        if proc.returncode == 0:
            return SandboxRun(outcome="passed", tail=tail)
        if proc.returncode == 1:
            return SandboxRun(outcome="failed", tail=tail)
        logger.warning("pytest exited %d: %s", proc.returncode, "\n".join(lines[-10:]))
        return SandboxRun(outcome="error", tail=tail)
```

- **Copy, then override.** The real repository is never written. Overrides are path-checked against the sandbox root, so a malicious `test_file_path` like `../../etc/x` can't escape.
- **Minimal environment.** Only `PATH`, `HOME`, locale and temp variables are passed through. The parent's `PYTEST_ADDOPTS` or `PYTHONPATH` could otherwise change which tests run, a classic "passes in CI, fails locally" trap.
- **Exit codes, not output parsing.** pytest returns 0 for passed, 1 for test failures and anything else for errors (collection error, usage error). Collapsing "error" into "failed" would let a syntax error in the new test count as a successful "red" run.
- **Timeout.** A hanging test becomes an outcome, not a hung reviewer.

The reviewer runs this twice: tests-only (must be **red**), then tests plus fix (must be **green**). The red run is what proves the test reproduces the bug. Without it, `assert average_order_value([Order("A", 1, 2.0)]) == 2.0` would sail through review while testing nothing new (`test_reviewer_requires_red_before_green`).

## The Deterministic Supervisor and Deadlock Guards

```python
ROUTES: dict[str, SwarmRole] = {
    "issue_report": SwarmRole.TRIAGE,
    "triage_result": SwarmRole.CODE_ANALYSIS,
    "analysis_result": SwarmRole.PATCH,
    "revision_request": SwarmRole.PATCH,
    "patch_proposal": SwarmRole.REVIEWER,
}

EXPECTED_OUTPUT: dict[SwarmRole, type[BaseModel]] = {
    SwarmRole.TRIAGE: TriageResult,
    SwarmRole.CODE_ANALYSIS: AnalysisResult,
    SwarmRole.PATCH: PatchProposal,
    SwarmRole.REVIEWER: ReviewVerdict,
}

VOLATILE_FIELDS = {"revision"}


@dataclass(frozen=True)
class SwarmLimits:
    max_hops: int = 12
    max_revisions: int = 3
    agent_timeout_s: float = 120.0
    total_timeout_s: float = 600.0


def fingerprint(recipient: SwarmRole, payload: BaseModel) -> str:
    body = payload.model_dump(mode="json", exclude=VOLATILE_FIELDS)
    canonical = json.dumps({"to": recipient.value, "payload": body}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()
```

The **routing table is data**, so you can print it, test it and diff it in code review. `EXPECTED_OUTPUT` closes the loop: an agent that returns the wrong type is caught at the boundary. The fingerprint excludes `revision`, because a proposal identical in everything but its revision number is the same proposal.

```python
class SwarmSupervisor:
    def __init__(
        self,
        agents: Mapping[SwarmRole, SwarmAgent],
        limits: SwarmLimits | None = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        missing = set(EXPECTED_OUTPUT) - set(agents)
        if missing:
            raise ValueError(f"missing agents: {sorted(m.value for m in missing)}")
        self._agents = dict(agents)
        self._limits = limits or SwarmLimits()
        self._clock = clock

    def run(self, issue: IssueReport) -> SwarmOutcome:
        limits = self._limits
        correlation_id = f"issue-{issue.issue_id}"
        transcript: list[SwarmEnvelope] = []
        verdicts: list[ReviewVerdict] = []
        seen: set[str] = set()
        analysis: AnalysisResult | None = None
        patch: PatchProposal | None = None
        revisions = 0
        hop = 0
        deadline = self._clock() + limits.total_timeout_s
        payload: BaseModel = issue

        def finish(status: SwarmStatus, reason: str) -> SwarmOutcome:
            logger.info("swarm %s: %s (%s)", correlation_id, status, reason)
            return SwarmOutcome(
                status=status,
                reason=reason,
                issue_id=issue.issue_id,
                hops=hop,
                revisions=revisions,
                patch=patch,
                verdicts=verdicts,
                transcript=transcript,
            )

        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swarm-agent")
        try:
            while True:
                # ---- terminal decisions on the reviewer's verdict
                if isinstance(payload, ReviewVerdict):
                    if payload.approved:
                        return finish("approved", f"revision {payload.revision} approved")
                    if revisions >= limits.max_revisions:
                        return finish("rejected", f"still rejected after {revisions} revision(s)")
                    assert analysis is not None and patch is not None
                    revisions += 1
                    payload = RevisionRequest(issue_id=issue.issue_id, analysis=analysis, previous=patch, verdict=payload)

                recipient = ROUTES.get(getattr(payload, "kind", ""))
                if recipient is None:
                    return finish("failed", f"no route for payload {type(payload).__name__}")

                # ---- deadlock guards
                if hop >= limits.max_hops:
                    return finish("deadlock", f"hop budget of {limits.max_hops} exhausted")
                fp = fingerprint(recipient, payload)
                if fp in seen:
                    return finish("deadlock", f"cycle detected: identical {payload.kind} sent to {recipient.value} twice")
                seen.add(fp)
                remaining = deadline - self._clock()
                if remaining <= 0:
                    return finish("timeout", f"total budget of {limits.total_timeout_s:.0f}s exhausted")

                transcript.append(
                    SwarmEnvelope(
                        message_id=f"{correlation_id}-h{hop:02d}-req",
                        correlation_id=correlation_id,
                        hop=hop,
                        sender=SwarmRole.SUPERVISOR,
                        recipient=recipient,
                        payload=payload,  # type: ignore[arg-type]
                    )
                )
                agent = self._agents[recipient]
                future = executor.submit(agent.handle, payload)
                try:
                    result = future.result(timeout=min(limits.agent_timeout_s, remaining))
                except FutureTimeoutError:
                    hop += 1
                    return finish("timeout", f"{recipient.value} exceeded {min(limits.agent_timeout_s, remaining):.2f}s")
                except (AgentError, LLMError, ValidationError) as exc:
                    hop += 1
                    return finish("failed", f"{recipient.value} failed: {exc}")
                except Exception as exc:  # an agent bug must not take down the supervisor
                    logger.exception("agent %s crashed", recipient.value)
                    hop += 1
                    return finish("failed", f"{recipient.value} crashed: {type(exc).__name__}: {exc}")
                hop += 1

                expected = EXPECTED_OUTPUT[recipient]
                if not isinstance(result, expected):
                    return finish("failed", f"{recipient.value} returned {type(result).__name__}, expected {expected.__name__}")
                transcript.append(
                    SwarmEnvelope(
                        message_id=f"{correlation_id}-h{hop - 1:02d}-res",
                        correlation_id=correlation_id,
                        hop=hop - 1,
                        sender=recipient,
                        recipient=SwarmRole.SUPERVISOR,
                        payload=result,  # type: ignore[arg-type]
                    )
                )
                if isinstance(result, AnalysisResult):
                    analysis = result
                elif isinstance(result, PatchProposal):
                    patch = result
                elif isinstance(result, ReviewVerdict):
                    verdicts.append(result)
                payload = result
        finally:
            # Python threads cannot be killed: a timed-out agent keeps running in the
            # background until it returns. For hard isolation, run agents in subprocesses.
            executor.shutdown(wait=False, cancel_futures=True)
```

Trace the guards in the order they run on every iteration:

1. **Verdict handling first.** Approved ends the run. Rejected either ends it (`max_revisions` reached) or is converted into a `RevisionRequest`. This is the only content-dependent branch.
2. **Hop budget** before dispatch, so the run ends as `deadlock` with the exact budget in the reason.
3. **Cycle check before delivery.** The fingerprint is computed for the message that's *about* to be sent. A repeat means the swarm already processed this exact input at this exact recipient, so the duplicate is never delivered. In `test_identical_resubmission_is_detected_as_cycle` the reviewer runs once, not twice.
4. **Total deadline**, with an injectable `clock`, so `test_total_budget_timeout` needs no sleeping.
5. **Per-agent timeout** via `future.result(timeout=min(agent_timeout, remaining))`. A slow agent is abandoned and the outcome returned promptly. As the `finally` comment says, Python can't kill the thread, so for hard isolation (runaway CPU or memory) run agents in subprocesses.
6. **Exception containment.** `AgentError`, `LLMError` and `ValidationError` are expected failure modes. Any other exception is an agent bug, logged with its traceback, and both become `failed` with the agent's name.

Message IDs are deterministic (`issue-1234-h03-res`): hop number plus direction. Two runs of the same scripted scenario produce byte-identical transcripts, which is what makes the routing tests exact.

## Running the Benchmark (lab05) and Reading the Transcript

```bash
python labs/lab05_bug_triage_swarm.py
```

The runner opens a real MCP stdio session (`RawStdioMCPClient` + `RawClientToolCaller`) to the ops server rooted at `labs/sample_repo`, wires the four agents with the scripted model, and runs the supervisor. Expected output:

```text
MCP session: m09-ops-server 1.0.0 via stdio (2025-11-25)
MCP tools/call frames: 14 (list_repo_files, read_repo_file, search_repo)

== routing transcript
issue-1234-h00-req     supervisor -> triage        issue_report
issue-1234-h00-res         triage -> supervisor    triage_result     ZeroDivisionError at /srv/app/inventory/pricing.py:30 [sev2]
issue-1234-h01-req     supervisor -> code_analysis triage_result     ZeroDivisionError at /srv/app/inventory/pricing.py:30 [sev2]
issue-1234-h01-res  code_analysis -> supervisor    analysis_result   inventory/pricing.py:30 in average_order_value() confidence=0.95
issue-1234-h02-req     supervisor -> patch         analysis_result   inventory/pricing.py:30 in average_order_value() confidence=0.95
issue-1234-h02-res          patch -> supervisor    patch_proposal    revision 1, 1 edit(s), test -> tests/test_pricing.py
issue-1234-h03-req     supervisor -> reviewer      patch_proposal    revision 1, 1 edit(s), test -> tests/test_pricing.py
issue-1234-h03-res       reviewer -> supervisor    review_verdict    approved=False (E501@inventory/pricing.py:31) tests red=skipped green=skipped
issue-1234-h04-req     supervisor -> patch         revision_request
issue-1234-h04-res          patch -> supervisor    patch_proposal    revision 2, 1 edit(s), test -> tests/test_pricing.py
issue-1234-h05-req     supervisor -> reviewer      patch_proposal    revision 2, 1 edit(s), test -> tests/test_pricing.py
issue-1234-h05-res       reviewer -> supervisor    review_verdict    approved=True (no findings) tests red=failed green=passed

OUTCOME: approved - revision 2 approved (hops=6, revisions=1)

--- a/inventory/pricing.py
+++ b/inventory/pricing.py
@@ -27,4 +27,7 @@
 def average_order_value(orders: Sequence[Order]) -> float:
     """Return the mean order total for ``orders``."""
     totals = [order_total(order) for order in orders]
+    if not totals:
+        # No orders yet this period: report 0.0 so dashboards still render.
+        return 0.0
     return round(sum(totals) / len(totals), 2)

+ appended to tests/test_pricing.py:
def test_average_order_value_empty_orders_returns_zero() -> None:
    assert average_order_value([]) == 0.0
```

Reading it:

- **h00/h01: facts, not guesses.** Triage reports the production path; Code Analysis maps it to `inventory/pricing.py:30`, verifies the line, and names the function.
- **h03: the first review rejects** for `E501` at line 31, the over-long comment the scripted model wrote. The test runs show `skipped`: static gates failed first, so the sandbox was never built.
- **h04: a `revision_request`**, constructed by the supervisor, goes back to the Patch Agent.
- **h05: approved**, with `red=failed green=passed`: the new test fails on the original code and passes with the fix.
- **9 MCP `tools/call` frames.** That's every repository read the swarm made, all visible on the wire.

With `--max-revisions 0` the same run stops after the first rejection:

```text
MCP session: m09-ops-server 1.0.0 via stdio (2025-11-25)
MCP tools/call frames: 9 (list_repo_files, read_repo_file, search_repo)

== routing transcript
issue-1234-h00-req     supervisor -> triage        issue_report
issue-1234-h00-res         triage -> supervisor    triage_result     ZeroDivisionError at /srv/app/inventory/pricing.py:30 [sev2]
issue-1234-h01-req     supervisor -> code_analysis triage_result     ZeroDivisionError at /srv/app/inventory/pricing.py:30 [sev2]
issue-1234-h01-res  code_analysis -> supervisor    analysis_result   inventory/pricing.py:30 in average_order_value() confidence=0.95
issue-1234-h02-req     supervisor -> patch         analysis_result   inventory/pricing.py:30 in average_order_value() confidence=0.95
issue-1234-h02-res          patch -> supervisor    patch_proposal    revision 1, 1 edit(s), test -> tests/test_pricing.py
issue-1234-h03-req     supervisor -> reviewer      patch_proposal    revision 1, 1 edit(s), test -> tests/test_pricing.py
issue-1234-h03-res       reviewer -> supervisor    review_verdict    approved=False (E501@inventory/pricing.py:31) tests red=skipped green=skipped

OUTCOME: rejected - still rejected after 0 revision(s) (hops=4, revisions=0)
```

and the script exits with status 1. Operationally, "not approved" must be distinguishable from "approved" without parsing text.

**Live mode** (`--live`) uses `AnthropicStructuredLLM(effort="high")` for all three LLM roles. Expect a different but equivalent fix (some models write `if not orders:`). The reviewer's gates, not the model, decide whether it ships.

## The Pytest Harness

`tests/test_triage_swarm.py` drives the swarm with `ScriptedLLM` and an in-process `DirectToolCaller` (same tool names and JSON shapes as the MCP server), plus one test over a real stdio subprocess. The core routing assertion:

```python
def test_reviewer_rejection_then_revision_is_approved(issue: IssueReport, sample_repo: Path) -> None:
    llm = triage_script()
    outcome = make_swarm(llm, sample_repo).run(issue)

    assert outcome.status == "approved", outcome.reason
    route = [(e.sender.value, e.recipient.value, e.payload.kind) for e in outcome.transcript]
    assert route == [
        ("supervisor", "triage", "issue_report"), ("triage", "supervisor", "triage_result"),
        ("supervisor", "code_analysis", "triage_result"), ("code_analysis", "supervisor", "analysis_result"),
        ("supervisor", "patch", "analysis_result"), ("patch", "supervisor", "patch_proposal"),
        ("supervisor", "reviewer", "patch_proposal"), ("reviewer", "supervisor", "review_verdict"),
        ("supervisor", "patch", "revision_request"), ("patch", "supervisor", "patch_proposal"),
        ("supervisor", "reviewer", "patch_proposal"), ("reviewer", "supervisor", "review_verdict"),
    ]
    first, second = outcome.verdicts
    assert not first.approved and [f.rule for f in first.findings] == ["E501"]
    assert second.approved and (second.tests_before_fix, second.tests_after_fix) == ("failed", "passed")
    assert outcome.revisions == 1 and outcome.hops == 6 and outcome.patch is not None and outcome.patch.revision == 2
    # the reviewer's findings were fed back to the PatchAgent on the revision
    revision_prompt = llm.calls_for("patch")[1].prompt
    assert "[E501]" in revision_prompt and 'previous_attempt revision="1"' in revision_prompt
    # analysis facts are computed, not hallucinated
    analysis = outcome.transcript[3].payload
    assert (analysis.file_path, analysis.line, analysis.function) == ("inventory/pricing.py", 30, "average_order_value")
    assert analysis.test_file_path == "tests/test_pricing.py"
    # the real repository was never modified
    assert "if not totals" not in (sample_repo / "inventory/pricing.py").read_text()
```

It asserts **the exact twelve-envelope route**, the rule that caused the rejection, that the **reviewer's finding text reached the Patch Agent's revision prompt**, that analysis facts were computed (file, line, function, test file), and that the real repository is untouched.

Deadlock handling is tested by scripting pathological agents:

```python
def test_identical_resubmission_is_detected_as_cycle(issue: IssueReport, sample_repo: Path) -> None:
    rev1, _ = triage_patch_drafts()
    llm = triage_script(patch_steps=[rev1, rev1, rev1])
    outcome = make_swarm(llm, sample_repo, run_tests=False).run(issue)
    assert outcome.status == "deadlock"
    assert "cycle detected" in outcome.reason and "patch_proposal" in outcome.reason
    assert len(outcome.verdicts) == 1  # the duplicate never reached the reviewer
```

```python
def test_agent_timeout(issue: IssueReport, sample_repo: Path) -> None:
    llm = triage_script()
    tools = DirectToolCaller(ToolSuite(ToolSuiteConfig(repo_root=sample_repo)))
    slow = SlowAgent()
    agents = {
        SwarmRole.TRIAGE: TriageAgent(llm),
        SwarmRole.CODE_ANALYSIS: slow,
        SwarmRole.PATCH: PatchAgent(llm, tools),
        SwarmRole.REVIEWER: ReviewerAgent(tools, sample_repo, run_tests=False),
    }
    try:
        outcome = SwarmSupervisor(agents, SwarmLimits(agent_timeout_s=0.1)).run(issue)
    finally:
        slow.release.set()
    assert outcome.status == "timeout" and "code_analysis exceeded" in outcome.reason
```

`SlowAgent` blocks on an `Event` that the test releases in `finally`, so the abandoned worker thread exits promptly and doesn't keep the interpreter alive. The MCP end-to-end test proves the swarm works over the real protocol and checks exactly which tools it used:

```python
def test_swarm_over_real_mcp_stdio_session(issue: IssueReport, sample_repo: Path) -> None:
    with RawStdioMCPClient(server_command(repo_root=sample_repo), env=server_env()) as mcp:
        mcp.initialize()
        outcome = make_swarm(triage_script(), sample_repo, tools=RawClientToolCaller(mcp)).run(issue)
        called = {f.message["params"]["name"] for f in mcp.frames if f.message.get("method") == "tools/call"}
    assert outcome.status == "approved"
    assert called == {"list_repo_files", "read_repo_file", "search_repo"}
```

The full harness also covers: chained tracebacks, ambiguous path mapping, label-based severity, exact-once edits, `max_revisions` → `rejected`, `max_hops` → `deadlock`, the total-budget timeout with a fake clock, agent crash and protocol-violation outcomes, fingerprint semantics, every reviewer rule (TST001 shadowing, API001, TST002 red-before-green, failing suite, STALE), and Patch Agent recovery from an unapplicable edit. Run it all:

```bash
cd /path/to/repo && python -m pytest modules/m09_multi_agent_mcp/tests
```

**Extending the solution.** Natural next steps that keep the architecture intact: an LLM "second reviewer" for semantic issues, layered *after* the mechanical gates and only able to reject, never to approve on its own; a consensus panel of three Patch Agents whose proposals are reviewed in parallel; and a GitHub MCP server in place of `labs/data/issue_1234.json` for intake. The supervisor doesn't change: a new agent is a new row in `ROUTES` and `EXPECTED_OUTPUT`.
