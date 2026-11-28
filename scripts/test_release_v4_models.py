#!/usr/bin/env python3
"""Pure release contract fixtures: no GitHub calls, model bytes or signing keys."""
from copy import deepcopy
import hashlib,json,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
import release_v4_models as r
from package_v4_profiles import catalogue_plan
from package_v4_rnnt import qualified_plan

def pin(name,byte=b'x'):
    return {'name':name,'bytes':len(byte),'sha256':hashlib.sha256(byte).hexdigest()}

def fixture():
    benchmark={'schema':1,'status':'COMPLETE_FROZEN_MATRIX_REPORT','matrix_sha256':'a'*64,'private_report_sha256':'b'*64,'planned_actual_requests':3,'valid_attempt_records':3,'successful_requests':2,'failed_requests':1,'technical_rows_with_issues':1,'precision_scope':'v4_fp32_only_legacy_int8_comparison'}
    receipt=r.canonical(benchmark)
    q,_=qualified_plan()
    bundles=[{'id':r.RNNT,'catalogue_sha256':r.digest(r.RNNT_CATALOGUE),'archive':pin(q['archive'])}]
    for name in r.SUPPLEMENTAL:
        plan=catalogue_plan(name)
        bundles.append({'id':name,'trusted_plan_sha256':plan.trusted_plan_sha256,'index':pin(name+'-index.json'),'volumes':[pin(v.name)for v in plan.volumes]})
    manifest={'schema':1,'application_tag':'v2.23.0','benchmark':{'status':'complete','matrix_sha256':'a'*64,'report_sha256':hashlib.sha256(receipt).hexdigest()},'bundles':bundles}
    return manifest,receipt

def draft(assets):
    return {'id':42,'tag_name':'v2.23.0','draft':True,'prerelease':False},[{'id':i+1,'name':a['name'],'size':a['bytes'],'digest':'sha256:'+a['sha256'],'state':'uploaded'}for i,a in enumerate(assets)]


class FakeDraft:
    """No network, real production secrets, or actual signing."""
    def __init__(self, model_assets, fail_upload=False):
        self.release,self.assets=draft(list(model_assets.values()))
        self.fail_upload=fail_upload
        self.uploads=[]
        self.published=False
    def remote_tag(self, commit):
        if commit!='c'*40:raise ValueError('changed mock source')
    def get(self):return deepcopy(self.release),deepcopy(self.assets)
    def download(self, asset, path):
        if asset['sha256']!=hashlib.sha256(b'x').hexdigest():raise ValueError('mock unknown download')
        path.write_bytes(b'x')
    def upload(self, release_id, path, pin):
        if release_id!=42 or not self.release['draft'] or any(x['name']==pin['name'] for x in self.assets):
            raise ValueError('mock clobber or wrong/published draft')
        if self.fail_upload:raise ValueError('mock upload interrupted')
        assert r.file_pin(path)==pin
        ident=max(x['id']for x in self.assets)+1
        self.assets.append({'id':ident,'name':pin['name'],'size':pin['bytes'],'digest':'sha256:'+pin['sha256'],'state':'uploaded'})
        self.uploads.append(pin['name']);return ident
    def publish(self, release_id, prerelease):
        assert release_id==42 and not prerelease and self.release['draft']
        self.release['draft']=False;self.published=True

def application_fixture(root):
    for name in r.application_asset_names('v2.23.0'):(root/name).write_bytes(b'x')
    names=sorted(name for name in r.application_asset_names('v2.23.0') if name.endswith(('.tar.gz','.deb')))
    rows=[f'{r.digest(root/name)}  {name}\n'for name in names]
    (root/'SHA256SUMS.txt').write_text(''.join(rows))
    for name,row in zip(names,rows,strict=True):(root/(name+'.sha256')).write_text(row)

class ReleaseContracts(unittest.TestCase):
    def test_exact_fixed_five_bundles_and_public_receipt(self):
        m,b=fixture();result=r.validate_manifest(m,b,'v2.23.0')
        self.assertEqual(len(result),12)
        self.assertEqual(len(set(result)),12)
        with self.assertRaises(ValueError):r.validate_manifest(m,b,'v2.23.1')
        for change in ('missing','mixed','foreign','bad_sha','bad_receipt','reordered'):
            x=deepcopy(m);bb=b
            if change=='missing':x['bundles'].pop()
            if change=='mixed':x['bundles'][2]['id']=r.SUPPLEMENTAL[0]
            if change=='foreign':x['bundles'][1]['volumes'][0]['name']='../../model.tar.gz'
            if change=='bad_sha':x['bundles'][1]['trusted_plan_sha256']='0'*64
            if change=='bad_receipt':bb=b+b'\n'
            if change=='reordered':x['bundles'][1]['volumes'].reverse()
            with self.subTest(change=change),self.assertRaises(ValueError):r.validate_manifest(x,bb,'v2.23.0')
    def test_complete_report_not_misrepresented_as_no_failure(self):
        m,b=fixture();x=json.loads(b);x['valid_attempt_records']=2
        bb=r.canonical(x);m['benchmark']['report_sha256']=hashlib.sha256(bb).hexdigest()
        with self.assertRaises(ValueError):r.validate_manifest(m,bb,'v2.23.0')
    def test_exact_draft_digest_size_and_identity(self):
        m,b=fixture();assets=r.validate_manifest(m,b,'v2.23.0');d,a=draft(list(assets.values()))
        ids=r.check_draft(d,a,'v2.23.0',assets)
        self.assertEqual(len(ids),12)
        for altered in (a[:-1],a+[dict(a[0],id=99)], [dict(a[0],size=999)]+a[1:], [dict(a[0],digest=None)]+a[1:], [dict(a[0],state='new')]+a[1:]):
            with self.assertRaises(ValueError):r.check_draft(d,altered,'v2.23.0',assets)
        with self.assertRaises(ValueError):r.check_draft(dict(d,draft=False),a,'v2.23.0',assets)
        with self.assertRaises(ValueError):r.check_draft(d,a,'v2.23.1',assets)
        with self.assertRaises(ValueError):r.check_draft(d,[dict(a[0],id=88)]+a[1:],'v2.23.0',assets,prior=ids)
    def test_strict_json_duplicate_fields(self):
        with self.assertRaises(ValueError):r.strict_json(b'{"schema":1,"schema":1}')
    def test_application_asset_set_exact(self):
        expected=r.application_asset_names('v2.23.0')
        self.assertIn('gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz',expected)
        self.assertIn('gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz.minisig',expected)
        self.assertNotIn('gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz.sha256.minisig',expected)
        with tempfile.TemporaryDirectory()as t:
            root=Path(t)
            for name in expected:(root/name).write_bytes(b'x')
            self.assertEqual(set(r.local_application_assets(root,'v2.23.0')),expected)
            (root/'surprise.txt').write_bytes(b'x')
            with self.assertRaises(ValueError):r.local_application_assets(root,'v2.23.0')
    def test_required_signing_secret_no_fallback(self):
        with self.assertRaises(ValueError):r.require_signing_key({})
        with self.assertRaises(ValueError):r.require_signing_key({'MINISIGN_SECRET_KEY':'','MINISIGN_PASSWORD':'placeholder'})
        # no signing performed, no key printed.
        self.assertEqual(r.require_signing_key({'MINISIGN_SECRET_KEY':'fixture'}),'fixture')

    def test_exact_app_checksums_before_signature_verification(self):
        with tempfile.TemporaryDirectory()as t:
            root=Path(t);application_fixture(root);pins=r.local_application_assets(root,'v2.23.0')
            with patch.object(r,'verify_signature') as mocked:
                r.verify_application_signatures(root,pins)
                self.assertEqual(mocked.call_count,12)
                (root/'SHA256SUMS.txt').write_text('missing\n')
                with self.assertRaises(ValueError):r.verify_application_signatures(root,pins)

    def test_draft_verification_and_complete_publish_or_fail_closed(self):
        manifest,benchmark=fixture();raw=r.canonical(manifest)
        pins=r.validate_manifest(manifest,benchmark,'v2.23.0');digest=hashlib.sha256(raw).hexdigest()
        for fail in (False,True):
            with self.subTest(upload_failure=fail),tempfile.TemporaryDirectory()as t:
                root=Path(t);dist=root/'dist';dist.mkdir();application_fixture(dist)
                fake=FakeDraft(pins,fail_upload=fail);receipt=root/'receipt.json';signed=[]
                def sign_fixture(path,destination,key,password,tag):
                    # This is intentionally not an actual signature/key.
                    signed.append(path.name);destination.write_bytes(b'synthetic-detached-fixture')
                checks={b['id']:'exact trusted installer closure verified'for b in manifest['bundles']}
                with patch.object(r,'read_release',return_value=(manifest,raw,benchmark,pins)), \
                     patch.object(r,'verify_source'),patch.object(r,'verify_model_closure',return_value=checks), \
                     patch.object(r,'verify_application_signatures'),patch.object(r,'sign_file',side_effect=sign_fixture), \
                     patch.dict(r.os.environ,{'MINISIGN_SECRET_KEY':'synthetic-only','MINISIGN_PASSWORD':''}):
                    r.verify_stage(fake,'v2.23.0','c'*40,digest,receipt)
                    self.assertEqual(fake.uploads,[])
                    if fail:
                        with self.assertRaises(ValueError):r.publish_stage(fake,'v2.23.0','c'*40,digest,receipt,dist)
                        self.assertFalse(fake.published);self.assertTrue(fake.release['draft'])
                    else:
                        r.publish_stage(fake,'v2.23.0','c'*40,digest,receipt,dist)
                        self.assertTrue(fake.published)
                        self.assertFalse(fake.release['draft'])
                        self.assertEqual(len(signed),15)
                        self.assertEqual(len(fake.assets),12+18+len(r.application_asset_names('v2.23.0')))

    def test_no_signature_or_manifest_has_no_draft_mutation(self):
        manifest,benchmark=fixture();pins=r.validate_manifest(manifest,benchmark,'v2.23.0')
        fake=FakeDraft(pins)
        with patch.dict(r.os.environ,{'MINISIGN_SECRET_KEY':''}):
            with self.assertRaises(ValueError):r.publish_stage(fake,'v2.23.0','c'*40,'b'*64,Path('absent'),Path('absent'))
        self.assertFalse(fake.published);self.assertEqual(fake.uploads,[])

    def test_workflow_gate_never_exposes_partial_combined_release(self):
        text=(r.ROOT/'.github/workflows/release.yml').read_text()
        self.assertIn("needs: [resolve-release, build, verify-v4-models]",text)
        self.assertIn("needs.verify-v4-models.result == 'success'",text)
        self.assertIn("if: needs.resolve-release.outputs.combined_v4 != 'true'\n        uses: softprops/action-gh-release",text)
        self.assertIn("needs.publish.result == 'success'",text)
        self.assertIn('always() && !cancelled()',text)
        self.assertIn("trap 'shred -u minisign.key 2>/dev/null || rm -f minisign.key' EXIT",text)
        self.assertIn('[ "$V4_ENABLED" = true ] && [ "$TARGET" = x86_64-unknown-linux-gnu ]',text)
        self.assertIn("needs.resolve-release.outputs.v4_enabled == 'true' && matrix.target == 'x86_64-unknown-linux-gnu'",text)
        self.assertIn('scripts/check-v4-release-binary.py --archive',text)
        verify=text.split('  verify-v4-models:',1)[1].split('  build:',1)[0]
        self.assertIn('contents: write',verify);self.assertIn('persist-credentials: false',verify);self.assertNotIn('MINISIGN_SECRET_KEY',verify)

if __name__=='__main__':unittest.main()
