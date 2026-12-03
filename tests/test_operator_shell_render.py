"""Exercise the real Jinja routes without starting the application's lifespan."""
import os
import sys
import tempfile
import unittest
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import patch

from operator_test_support import Client

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

NAV = [('/', 'Камеры'), ('/presence', 'Рабочее время'), ('/global', 'Журнал'),
       ('/employees', 'Сотрудники'), ('/recordings', 'Записи'), ('/settings', 'Настройки'), ('/debug', 'Диагностика')]
DETAILS = [('/cameras/1', '/', 'Камера'), ('/employees/new', '/employees', 'Новый сотрудник'),
           ('/employees/1', '/employees', 'Сотрудник'),
           ('/global/visits/7d927566-21be-5772-9db5-af51fedb8cc6', '/global', 'Наблюдение человека')]


class Shell(HTMLParser):
    def __init__(self):
        super().__init__()
        self.main = []
        self.headings = []
        self.links = []
        self.assets = []
        self.in_nav = self.in_heading = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'main':
            self.main.append(attrs.get('id'))
        if tag == 'h1':
            self.in_heading = True
            self.headings.append('')
        if tag == 'nav' and attrs.get('id') == 'app-nav':
            self.in_nav = True
        if self.in_nav and tag == 'a':
            self.links.append((attrs['href'], attrs.get('aria-current')))
        if tag in ('link', 'script'):
            asset = attrs.get('href') if tag == 'link' else attrs.get('src')
            if asset:
                self.assets.append(asset)

    def handle_endtag(self, tag):
        if tag == 'nav':
            self.in_nav = False
        if tag == 'h1':
            self.in_heading = False

    def handle_data(self, data):
        if self.in_heading:
            self.headings[-1] += data


class OperatorShellRendering(unittest.TestCase):
    def test_operator_pages_keep_one_main_heading_and_current_navigation(self):
        with tempfile.TemporaryDirectory(prefix='operator-shell-test-') as root, patch.dict(
                os.environ, {'NA_MESTE_EVALUATION_ROOT': str(Path(root).resolve())}):
            from main import app, engine
            self.addCleanup(engine.dispose)
            client = Client(app)
            for path, active, title in [(path, path, title) for path, title in NAV] + DETAILS:
                with self.subTest(path=path):
                    status, _, body = client.request('GET', path)
                    self.assertEqual(status, 200)
                    shell = Shell()
                    shell.feed(body.decode())
                    self.assertEqual(shell.main, ['main-content'])
                    self.assertEqual([text.strip() for text in shell.headings], [title])
                    self.assertEqual(shell.links, [(href, 'page' if href == active else None) for href, _ in NAV])
                    for asset in shell.assets:
                        self.assertTrue(asset.startswith('/static/'), asset)
            status, _, _ = client.request('GET', '/ui')
            self.assertEqual(status, 404)


if __name__ == '__main__':
    unittest.main()
