import unittest
import cv2
import numpy as np
from coloring_repair.repair import repair
from coloring_repair.inference import predict_full_udf

class PipelineTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(4)
        self.clean=np.full((100,100),255,np.uint8)
        cv2.rectangle(self.clean,(10,10),(90,90),0,2)
        cv2.line(self.clean,(50,10),(50,90),0,2)
        self.damaged=self.clean.copy();self.damaged[47:54,48:53]=255

    def test_supported_gap(self):
        udf=np.full(self.clean.shape,9,np.float32)
        udf[self.clean==0]=0
        out,labels,accepted,_=repair(self.damaged,udf)
        self.assertGreater(len(accepted),0)
        self.assertNotEqual(labels[35,30],labels[35,70])
        np.testing.assert_array_equal(out[self.damaged<=127],self.damaged[self.damaged<=127])
        np.testing.assert_array_equal(labels,cv2.connectedComponents((out>127).astype(np.uint8),connectivity=4)[1])

    def test_reject_unsupported(self):
        out,_,accepted,_=repair(self.damaged,np.full(self.clean.shape,9,np.float32))
        self.assertEqual(len(accepted),0)
        np.testing.assert_array_equal(out,self.damaged)

    def test_tiling_with_stub(self):
        class Stub:
            def run(self,_,inputs):
                assert inputs['tiles'].shape==(1,1,512,512)
                return [np.full((1,1,512,512),0.25,np.float32)]
        for shape in [(100,300),(900,900)]:
            out=predict_full_udf(np.zeros(shape,np.uint8),Stub())
            self.assertEqual(out.shape,shape)
            np.testing.assert_allclose(out,2.5,atol=1e-5)

if __name__=='__main__':unittest.main()
