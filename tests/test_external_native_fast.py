import unittest
from unittest.mock import patch
import torch
from evaluation.external_native_fast import batches,score_batch
from evaluation.external_native_fast_ops import enable_df_batches,preserve_convolution_rounding


class FastEvaluationTests(unittest.TestCase):
    def test_oom_splits_batch_without_losing_or_reordering_scores(self):
        items=[(dict(row_index=i,audio_path=str(i)),torch.full((1,400),float(i)),.025,None) for i in range(5)]
        def infer(model,waves,family,device):
            if len(waves)>2:raise torch.cuda.OutOfMemoryError('test')
            out=torch.tensor([[w[0,0],-w[0,0]] for w in waves]); return out,out.softmax(1)
        with patch('evaluation.external_native_fast.infer_batch',side_effect=infer):
            result=score_batch(None,items,'antideepfake','cpu')
        self.assertEqual([r[0] for r in result],list(range(5)))
        self.assertEqual([r[1][0] for r in result],list(range(5)))

    def test_single_record_oom_is_explicit_never_fabricates_a_score(self):
        item=(dict(row_index=0,audio_path='long.wav'),torch.zeros(1,400),.025,None)
        with patch('evaluation.external_native_fast.infer_batch',side_effect=torch.cuda.OutOfMemoryError('test')):
            with self.assertRaisesRegex(RuntimeError,'Full-recording GPU OOM'):
                score_batch(None,[item],'antideepfake','cpu')

    def test_batch_plan_keeps_all_valid_rows_and_isolates_long_recordings(self):
        items=[(dict(row_index=i),torch.zeros(1,n),n/16000,None) for i,n in enumerate([400,64000,64000,1000000,1000])]
        items.append((dict(row_index=5),None,None,'empty'))
        plan=list(batches(items,4,256000))
        self.assertEqual(sorted(x[0]['row_index'] for b in plan for x in b),list(range(5)))
        self.assertTrue(all(len(b)==1 or max(x[1].numel() for x in b)*len(b)<=256000 for b in plan))
        self.assertTrue(any(len(b)==1 and b[0][0]['row_index']==3 for b in plan))

    def test_df_batch_hook_preserves_single_and_batched_inputs(self):
        class Model(torch.nn.Module):
            def __init__(self):super().__init__();self.ssl_model=torch.nn.Identity()
            def forward(self,x):return self.ssl_model(x.unsqueeze(0))
        model=Model();enable_df_batches(model)
        for b in [1,4]:
            x=torch.randn(b,64600)
            torch.testing.assert_close(model(x),x,rtol=0,atol=0)
        x=torch.randn(64600);torch.testing.assert_close(model(x),x.unsqueeze(0),rtol=0,atol=0)

    def test_convolution_wrapper_matches_independent_author_calls(self):
        model=torch.nn.Sequential(torch.nn.Conv1d(2,3,3,padding=1),torch.nn.GELU()).eval()
        x=torch.randn(4,2,17)
        expected=torch.cat([model(row.unsqueeze(0)) for row in x])
        preserve_convolution_rounding(model)
        torch.testing.assert_close(model(x),expected,rtol=0,atol=0)


if __name__=='__main__':unittest.main()
