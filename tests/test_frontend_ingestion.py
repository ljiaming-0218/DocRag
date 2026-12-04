from pathlib import Path

from playwright.sync_api import Route, sync_playwright

from test_frontend_smoke import frontend_server, json_response, launch_browser


USER = {
    "user_id": "user-ingestion",
    "username": "ingestion-user",
    "default_user_type": "general",
}


def login(page):
    page.locator("#usernameInput").fill(USER["username"])
    page.locator("#passwordInput").fill("password-123")
    page.locator("#authButton").click()
    page.locator("#appView:not(.hidden)").wait_for()


def upload(page, tmp_path: Path):
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.7\n%%EOF\n")
    page.locator("#openUploadButton").click()
    page.locator("#pdfFile").set_input_files(str(pdf))
    page.locator("#pdfReviewUpload button").click()
    page.locator("#pdfReviewList li").first.wait_for()


def make_routes(state):
    def handle(route: Route):
        request = route.request
        url = request.url
        if url.endswith("/auth/login") and request.method == "POST":
            return json_response(route, {"access_token": "token-ingestion", "user": USER})
        if url.endswith("/auth/me"):
            return json_response(route, USER)
        if any(part in url for part in ("/users/user-ingestion/documents",
                                        "/knowledge-bases?", "/conversations?")):
            return json_response(route, [])
        if url.endswith("/pdf-reviews/doc-1/retry") and request.method == "POST":
            state.update(status="queued", retry_calls=state.get("retry_calls", 0) + 1)
            return json_response(route, {"document_id": "doc-1"}, 202)
        if url.endswith("/pdf-reviews") and request.method == "POST":
            state["submitted"] = True
            return json_response(route, {"document_id": "doc-1"}, 202)
        if url.endswith("/pdf-reviews"):
            state["query_calls"] = state.get("query_calls", 0) + 1
            if state.pop("query_error", False):
                return json_response(route, {"message": "temporary failure"}, 503)
            documents = [{
                "document_id": "doc-1",
                "filename": "paper.pdf",
                "status": state["status"],
                "error_code": "PDF_PARSE_FAILED",
                "index_job": state.get("index_job"),
                "has_active_index": state.get("has_active_index", False),
            }] if state.get("submitted") else []
            return json_response(route, {"enabled": True, "documents": documents})
        return route.continue_()
    return handle


def test_ingestion_progress_failure_retry_and_timer_cleanup(tmp_path: Path):
    state = {"status": "parsing"}
    with frontend_server() as url, sync_playwright() as playwright:
        browser = launch_browser(playwright)
        page = browser.new_page()
        page.route("**/*", make_routes(state))
        page.goto(url, wait_until="networkidle")
        login(page)
        upload(page, tmp_path)
        row = page.locator("#pdfReviewList li").filter(has_text="paper.pdf")
        row.filter(has_text="MinerU").wait_for()

        state["status"] = "failed"
        row.filter(has_text="PDF_PARSE_FAILED").wait_for()
        row.get_by_role("button").click()
        row.filter(has_text="待解析").wait_for()
        assert state["retry_calls"] == 1

        page.locator("#pdfReviewDialog form[method=dialog] button").click()
        page.locator("#pdfReviewDialog").wait_for(state="hidden")
        queries = state["query_calls"]
        page.wait_for_timeout(2100)
        assert state["query_calls"] == queries
        browser.close()


def test_ingestion_refresh_restores_pending_job(tmp_path: Path):
    state = {"status": "parsing"}
    with frontend_server() as url, sync_playwright() as playwright:
        browser = launch_browser(playwright)
        page = browser.new_page()
        page.route("**/*", make_routes(state))
        page.goto(url, wait_until="networkidle")
        login(page)
        upload(page, tmp_path)

        state.update(status="published", index_job={"status": "running", "stage": "embedding"})
        page.reload(wait_until="networkidle")
        page.locator("#appView:not(.hidden)").wait_for()
        page.locator("#openUploadButton").click()
        row = page.locator("#pdfReviewList li").filter(has_text="paper.pdf")
        row.filter(has_text="生成向量").wait_for()

        state.update(has_active_index=True, index_job={"status": "completed", "stage": "completed"})
        row.filter(has_text="索引完成").wait_for()
        browser.close()


def test_transient_query_errors_do_not_mark_job_failed(tmp_path: Path):
    state = {"status": "parsing"}
    with frontend_server() as url, sync_playwright() as playwright:
        browser = launch_browser(playwright)
        page = browser.new_page()
        page.route("**/*", make_routes(state))
        page.goto(url, wait_until="networkidle")
        login(page)
        upload(page, tmp_path)

        state["query_error"] = True
        page.locator("#pdfReviewStatus").filter(has_text="temporary failure").wait_for()
        assert page.locator("#pdfReviewList li button").count() == 0
        state["status"] = "cleaning"
        page.locator("#pdfReviewList li").filter(has_text="规则初洗中").wait_for()
        browser.close()
