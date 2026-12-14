import unittest
import json
import subprocess
import tempfile
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

from lettuce_ai.error_audit import camera_diagnostics, make_review_handler, mask_geometry, review_flags, select_cases


class ErrorAuditTests(unittest.TestCase):
    def test_geometry_flags_are_signals_and_keep_normal_small_plants_possible(self):
        normal=mask_geometry({'bbox':[20,20,20,20],'area':300},100,100)
        self.assertEqual(review_flags(normal),[])
        border=mask_geometry({'bbox':[0,10,30,3],'area':24},100,100)
        self.assertIn('image_border_contact',review_flags(border))
        self.assertIn('elongated_bbox',review_flags(border))
        self.assertIn('low_bbox_fill',review_flags(border))
        self.assertNotIn('defective',border)

    def test_invalid_bbox_or_area_rejected(self):
        for ann in ({'bbox':[-1,1,4,4],'area':8},{'bbox':[0,0,4,4],'area':17}):
            with self.assertRaises(ValueError):mask_geometry(ann,100,100)

    def test_matched_DAT_avoids_pooled_camera_ranking_error(self):
        photos=[{'camera_id':'cam0','truth':10,'predicted':12},
                {'camera_id':'cam0','truth':40,'predicted':20},
                {'camera_id':'cam1','truth':10,'predicted':13}]
        result=camera_diagnostics(photos)
        self.assertEqual(result['common_DAT_days'],[10])
        self.assertGreater(result['all_photos'][0]['mae_days'],result['all_photos'][1]['mae_days'])
        self.assertLess(result['common_DAT_comparison'][0]['mae_days'],result['common_DAT_comparison'][1]['mae_days'])

    def test_case_selection_is_deterministic_photo_unique_and_not_human_truth(self):
        rows=[]
        for day in (12,20,35,45):
            for n in range(20):
                for ann in range(2):
                    rows.append({'truth':day,'camera_id':'cam'+str(n%2),'image_id':f'image_{day}_{n}',
                                 'annotation_id':day*100+n*2+ann,'absolute_error_days':float(n+ann),
                                 'flags':['image_border_contact'] if n<4 else []})
        a=select_cases(rows);b=select_cases(list(reversed(rows)))
        self.assertEqual([(r['image_id'],r['annotation_id']) for r in a],[(r['image_id'],r['annotation_id']) for r in b])
        self.assertEqual(len(a),48)
        self.assertEqual(len({r['image_id'] for r in a}),48)
        self.assertTrue(any(r['selection_role']=='same_DAT_camera_low_error_control' for r in a))
        self.assertTrue(all('human_confirmed' not in r and 'quality_verdict' not in r for r in a))

    def test_quality_browser_confirmation_and_csv_contract(self):
        root=Path(__file__).resolve().parents[1]
        template=(root/'src/lettuce_ai/static/quality_review.html').read_text(encoding='utf-8')
        data={'batch_sha256':'batch_one','records':[{'review_id':'quality_001','selection_role':'high_error',
               'image_id':'synthetic','annotation_id':1,'camera_id':'cam0','truth':15,'predicted':25.,'error_days':10.,
               'mask_fraction':.01,'bbox_fill':.6,'flags':[],'season_id':'2nd','image_sha256':'synthetic'}]}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'review.html';path.write_text(template.replace('__REVIEW_DATA__',json.dumps(data)),encoding='utf-8')
            result=subprocess.run(['node',str(root/'tests/quality_client.test.mjs'),str(path)],capture_output=True,text=True,encoding='utf-8')
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_review_server_is_read_only_and_rejects_nonlocal_host(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'index.html').write_text('synthetic review',encoding='utf-8')
            server=ThreadingHTTPServer(('127.0.0.1',0),make_review_handler(root,0))
            port=server.server_port;server.RequestHandlerClass=make_review_handler(root,port)
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                for host,expected in [(f'127.0.0.1:{port}',200),('external.invalid',403)]:
                    conn=HTTPConnection('127.0.0.1',port,timeout=5);conn.request('GET','/',headers={'Host':host})
                    response=conn.getresponse();self.assertEqual(response.status,expected);response.read();conn.close()
                conn=HTTPConnection('127.0.0.1',port,timeout=5);conn.request('POST','/',body='change',headers={'Host':f'127.0.0.1:{port}'})
                response=conn.getresponse();self.assertEqual(response.status,501);response.read();conn.close()
                self.assertEqual((root/'index.html').read_text(encoding='utf-8'),'synthetic review')
            finally:server.shutdown();server.server_close();thread.join(timeout=2)
