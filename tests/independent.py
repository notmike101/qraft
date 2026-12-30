"""Check the independent task keys against the local library, without model inference."""
import asyncio
import email.errors
from email.message import EmailMessage
from email import policy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import holdout as h
import agent15


class Independent(unittest.TestCase):
    def test_feedback(self):
        for case in h.CASES:
            for i,table in enumerate((h.LOOKUPS,h.EDITS,h.EXPECTED,h.ANSWERS)):
                state,message = h.feedback(case,i,json.dumps(table[case]))
                self.assertTrue(state["passed"])
                self.assertEqual(bool(message),i<3)
                for bad in ("","null","true","not JSON",'{"x":1,"x":1}'):
                    self.assertFalse(h.feedback(case,i,bad)[0]["passed"])
            incorrect = dict(h.EDITS[case])
            incorrect[next(iter(incorrect))] = "exit()"
            self.assertFalse(h.feedback(case,1,json.dumps(incorrect))[0]["passed"])
            numeric = {k:int(v) for k,v in h.ANSWERS[case].items()}
            self.assertFalse(h.feedback(case,3,json.dumps(numeric))[0]["passed"])

    def test_real_sources(self):
        for case in h.CASES:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)/case
                agent15.prepare(root,case,False)
                manifest = json.loads((root/"manifest.json").read_bytes())
                self.assertGreater(len(manifest),20)
                self.assertTrue(all(t["path"].startswith("Lib/") for t in manifest))
                self.assertEqual(len(set(t["sha256"] for t in manifest)),len(manifest))
                self.assertEqual(len(list(root.glob("turn-*.txt"))),1)
                self.assertIn(h.QUESTIONS[case],(root/f"result-{max(t['group'] for t in manifest)}.txt").read_text())

    def test_mail(self):
        self.assertEqual(EmailMessage.get_payload.__module__,h.LOOKUPS["mail"]["module"])
        self.assertIn(h.LOOKUPS["mail"]["decoder"],EmailMessage.get_payload.__code__.co_names)
        for strict in (False,True):
            p = EmailMessage(policy=policy.default.clone(raise_on_defect=strict))
            p["Content-Transfer-Encoding"] = "base64"
            p.set_payload("YW!Jj")
            self.assertFalse(p.defects)
            if strict:
                with self.assertRaises(email.errors.InvalidBase64CharactersDefect):
                    p.get_payload(decode=True)
            else:
                self.assertEqual(p.get_payload(decode=True),b"abc")
                self.assertIsInstance(p.defects[0],email.errors.InvalidBase64CharactersDefect)

    def test_batch(self):
        async def run():
            loop = asyncio.get_running_loop()
            a,b,c,d = (loop.create_future() for _ in range(4))
            bundle = asyncio.gather(a,b,c,d,return_exceptions=True)
            b.set_exception(TimeoutError())
            c.set_result(0)
            d.cancel()
            await asyncio.sleep(0)
            self.assertFalse(a.cancelled())
            a.set_result(7)
            result = await bundle
            fixture = [dict(id=k,value=type(v).__name__ if isinstance(v,BaseException) else v,
                            failed=isinstance(v,BaseException)) for k,v in zip("ABCD",result,strict=True)]
            self.assertEqual(fixture,h.EXPECTED["batch"])
            waiter = loop.create_future()
            pending = asyncio.gather(waiter,return_exceptions=True)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            self.assertTrue(waiter.cancelled())
        self.assertEqual(asyncio.gather.__module__,h.LOOKUPS["batch"]["module"])
        self.assertEqual(asyncio.CancelledError.__base__.__name__,h.LOOKUPS["batch"]["cancel_base"])
        asyncio.run(run())


if __name__=="__main__":
    unittest.main()
