from config import Settings


def test_cors_defaults_include_the_nextjs_dev_server():
    # The Next.js dev server runs on 9002; the old default (5173, Vite) silently blocked the dashboard.
    assert "http://localhost:9002" in Settings(_env_file=None).cors_origins
