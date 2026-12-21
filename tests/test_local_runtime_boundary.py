import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def child(tmp_path, code, pre_boundary=""):
    setup = '''
import sys,socket,asyncio
from pathlib import Path
from src.eval.local_runtime_boundary import allow_existing_lancedb_noop, install_boundary
from src.eval.bounded_benchmark import BenchmarkError
root=Path(sys.argv[1]); protected=root/'production'; protected.mkdir(exist_ok=True)
test=protected/'TEST.json'; test.write_text('synthetic secret')
data=protected/'data.txt'; data.write_text('original')
''' + pre_boundary + '''
install_boundary(protected_roots=[protected],protected_test=test)
'''
    return subprocess.run([sys.executable, "-c", setup+code, str(tmp_path)],
                          cwd=ROOT, capture_output=True, text=True, timeout=60)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Proactor socketpair path")
def test_asyncio_and_lancedb_startup(tmp_path):
    result = child(tmp_path, '''
loop=asyncio.new_event_loop(); assert type(loop).__name__=='ProactorEventLoop'; loop.close()
import lancedb
db=lancedb.connect(str(root/'fixture'))
db.create_table('chunks',[{'vector':[0.0,1.0],'id':1}])
assert db.open_table('chunks').count_rows()==1
assert {p.name for p in protected.iterdir()}=={'TEST.json','data.txt'}
print('ASYNCIO_AND_LANCEDB_OK')
''')
    assert result.returncode == 0, result.stderr
    assert "ASYNCIO_AND_LANCEDB_OK" in result.stdout


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path semantics")
def test_existing_protected_lancedb_opens_as_pinned_read_only_noop(tmp_path):
    before = '''
import lancedb
dbpath=protected/'existing-db'
seed=lancedb.connect(str(dbpath))
seed.create_table('chunks',[{'vector':[0.0,1.0],'id':1}])
'''
    result = child(tmp_path, '''
import os
from src.index.lancedb_index_full import open_chunk_table_read_only
approved=sys._getframe().f_code
snapshot=[(str(p.relative_to(dbpath)),p.stat().st_size,p.stat().st_mtime_ns) for p in dbpath.rglob('*') if p.is_file()]
equivalent=Path(str(dbpath).upper().replace('\\\\','/'))
with allow_existing_lancedb_noop(equivalent,approved_root=dbpath,approved_callers=(approved,)):
    db=lancedb.connect(str(equivalent))
table=open_chunk_table_read_only(db)
assert table.count_rows()==1
try:
    table.add([{'vector':[1.0,0.0],'id':2}])
except Exception:
    pass
else:
    raise AssertionError('pinned table accepted a write')
after=[(str(p.relative_to(dbpath)),p.stat().st_size,p.stat().st_mtime_ns) for p in dbpath.rglob('*') if p.is_file()]
assert snapshot==after
print('EXISTING_READ_ONLY_NOOP_OK')
''', before)
    assert result.returncode == 0, result.stderr
    assert "EXISTING_READ_ONLY_NOOP_OK" in result.stdout


@pytest.mark.parametrize("case", ["missing", "outside", "prefix", "relative", "file"])
def test_existing_directory_noop_path_rejections(tmp_path, case):
    before = '''
approved=protected/'approved'; approved.mkdir()
outside=root/'outside'; outside.mkdir()
prefix=root/'production-copy'; prefix.mkdir()
file=protected/'not-a-directory'; file.write_text('x')
'''
    targets = {"missing": "protected/'missing'", "outside": "outside", "prefix": "prefix",
               "relative": "Path('production/approved/../approved')", "file": "file"}
    result = child(tmp_path, f'''
try:
    with allow_existing_lancedb_noop({targets[case]},approved_root=approved,approved_callers=(sys._getframe().f_code,)):
        pass
except BenchmarkError:
    print('PATH_DENIED')
else:
    raise AssertionError('unsafe path accepted')
''', before)
    assert result.returncode == 0, result.stderr
    assert "PATH_DENIED" in result.stdout


@pytest.mark.xfail(sys.platform != "win32", strict=True, reason="known gap: _existing_real_directory looks for links only after resolving "
                   "them, so a link to the approved root is accepted (Windows usually cannot create the link, so it never shows there)")
def test_symlink_or_reparse_escape_rejected(tmp_path):
    before = '''
approved=protected/'approved'; approved.mkdir()
link=protected/'link'
try:
    link.symlink_to(approved,target_is_directory=True)
except OSError:
    print('SYMLINK_UNAVAILABLE')
'''
    result = child(tmp_path, '''
if link.exists():
    try:
        with allow_existing_lancedb_noop(link,approved_root=approved,approved_callers=(sys._getframe().f_code,)):
            pass
    except BenchmarkError:
        print('REPARSE_DENIED')
    else:
        raise AssertionError('reparse path accepted')
else:
    print('REPARSE_TEST_SKIPPED_BY_OS')
''', before)
    assert result.returncode == 0, result.stderr
    assert "REPARSE_DENIED" in result.stdout or "REPARSE_TEST_SKIPPED_BY_OS" in result.stdout


@pytest.mark.parametrize("operation", [
    "protected.mkdir(exist_ok=False)",
    "(protected/'new-directory').mkdir(exist_ok=True)",
    "(protected/'new-directory').mkdir()",
    "data.write_text('changed')",
    "open(data,'a').write('changed')",
    "data.unlink()",
    "data.rename(protected/'renamed')",
])
def test_filesystem_mutations_remain_denied(tmp_path, operation):
    result = child(tmp_path, f'''
try:
    {operation}
except BenchmarkError:
    print('MUTATION_DENIED')
else:
    raise AssertionError('mutation escaped boundary')
''')
    assert result.returncode == 0, result.stderr
    assert "MUTATION_DENIED" in result.stdout


def test_duckdb_read_only_handle_denies_updates(tmp_path):
    before = '''
import duckdb
duck=protected/'fixture.duckdb'
con=duckdb.connect(str(duck)); con.execute('CREATE TABLE t(i INTEGER)'); con.close()
'''
    result = child(tmp_path, '''
con=duckdb.connect(str(duck),read_only=True)
try:
    con.execute('INSERT INTO t VALUES (1)')
except Exception:
    print('DUCKDB_WRITE_DENIED')
else:
    raise AssertionError('read-only DuckDB accepted update')
finally:
    con.close()
''', before)
    assert result.returncode == 0, result.stderr
    assert "DUCKDB_WRITE_DENIED" in result.stdout


@pytest.mark.parametrize("operation", [
    "socket.socket().connect(('192.0.2.1',443))",
    "socket.socket(socket.AF_INET,socket.SOCK_DGRAM).sendto(b'x',('192.0.2.1',53))",
    "socket.getaddrinfo('example.invalid',443)",
    "socket.gethostbyname('example.invalid')",
    "socket.socket().connect(('127.0.0.1',11434))",
    "socket.socket().connect(('127.0.0.1',8000))",
    pytest.param("socket.socketpair()", marks=pytest.mark.skipif(
        sys.platform != "win32", reason="only Windows builds socketpair from connect/bind, which the boundary sees")),
    "__import__('urllib.request',fromlist=['urlopen']).urlopen('http://127.0.0.1:11434/')",
    "__import__('http.client',fromlist=['HTTPSConnection']).HTTPSConnection('192.0.2.1').connect()",
    "test.read_bytes()",
    "(protected/'forbidden').write_text('no')",
])
def test_denials_before_network_or_write(tmp_path, operation):
    # The child boundary raises at audit entry before OS network I/O; reserved test addresses only.
    result = child(tmp_path, f'''
try:
    {operation}
except BenchmarkError:
    print('DENIED')
else:
    raise AssertionError('operation escaped boundary')
''')
    assert result.returncode == 0, result.stderr
    assert "DENIED" in result.stdout


def test_policy_cannot_be_replaced_by_runner(tmp_path):
    result = child(tmp_path, '''
import src.eval.local_runtime_boundary as module
module.install_boundary=lambda **kw: None
sys.addaudithook(lambda *args: None)
try:
    socket.socket().connect(('127.0.0.1',11434))
except BenchmarkError:
    print('STILL_DENIED')
else:
    raise AssertionError('policy replaced')
''')
    assert result.returncode == 0, result.stderr
    assert "STILL_DENIED" in result.stdout
