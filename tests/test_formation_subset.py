"""Only selected pixels may be acquired; metadata can cover the full train pool."""
import hashlib
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"scripts"),str(ROOT/"src")]
import formation_imagenet_ranges as ranges
from formation_imagenet_lock import indexed_rows


class SubsetTest(unittest.TestCase):
    def setUp(self):
        patch_url=mock.patch.object(ranges,"download_url",return_value="https://example.invalid/class.tar")
        patch_url.start()
        self.addCleanup(patch_url.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rel = "n01440764/n01440764_10026.JPEG"
        self.body = b"fixture bytes"
        self.sha = hashlib.sha256(self.body).hexdigest()
        entry = tarfile.TarInfo(Path(self.rel).name)
        entry.size = len(self.body)
        self.member = entry.tobuf()+self.body

    def response(self, status=206):
        res = mock.MagicMock()
        res.__enter__.return_value = res
        res.status_code = status
        res.headers = {"Content-Range":f"bytes 1024-{1023+len(self.member)}/2000"}
        res.raw = io.BytesIO(self.member)
        return res

    def test_exact_member_and_cache(self):
        others = dict([(self.rel,(1024,len(self.body))),("n01440764/n01440764_2.JPEG",(0,10))])
        with mock.patch.object(ranges.requests.Session,"get",return_value=self.response()) as get:
            for _ in range(2):
                ranges.materialize([(self.rel,self.sha)],self.root,others)
            self.assertEqual(get.call_count,1)
            self.assertEqual((self.root/self.rel).read_bytes(),self.body)
            self.assertFalse((self.root/"n01440764/n01440764_2.JPEG").exists())

    def test_rejects_full_response_before_body_and_bad_digest(self):
        for status in [200,206]:
            response = self.response(status)
            with mock.patch.object(ranges.requests.Session,"get",return_value=response):
                with self.assertRaises(ValueError):
                    ranges.materialize([(self.rel,"f"*64)],self.root,{self.rel:(1024,len(self.body))})
                if status==200:
                    self.assertEqual(response.raw.tell(),0)
                self.assertFalse((self.root/self.rel).exists())

    def test_metadata_does_not_require_pixels_and_refuses_bad_member(self):
        source = self.root/"meta.csv"
        source.write_text(f"path,sha256\n{self.rel},{self.sha}\n")
        self.assertEqual(next(indexed_rows(source,self.root,{self.rel}))[1],self.root/self.rel)
        self.assertFalse((self.root/self.rel).exists())
        with self.assertRaises(ValueError):
            list(indexed_rows(source,self.root,{}))


if __name__=="__main__":
    unittest.main()
