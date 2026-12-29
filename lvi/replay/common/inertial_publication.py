"""Bound a proposed output correction using the IMU motion available at this exposure."""
import numpy as np
from scipy.spatial.transform import Rotation
from imu_factors import Inertial

class InertialPublication:
    def __init__(self,folder):
        self.imu=Inertial(folder)
        self.previous=None

    @staticmethod
    def project(proposal, prediction):
        squared=proposal@proposal
        if squared<1e-20:return 0.
        return float(np.clip((proposal@prediction)/squared,0.,1.))

    def step(self,stamp,native,proposed):
        out=native.copy();a=b=0.
        if self.previous is not None and not np.array_equal(native,proposed):
            prev_stamp,last=self.previous
            m=self.imu.between(prev_stamp,stamp)
            v=self.imu.velocity(prev_stamp)
            if m is not None and v is not None:
                dt=m['dt'];R=last[:3,:3]
                expected=last[:3,3]+v*dt+.5*m['g']*dt**2+R@m['dp']
                shift=proposed[:3,3]-native[:3,3]
                turn=Rotation.from_matrix(proposed[:3,:3]@native[:3,:3].T).as_rotvec()
                expected_turn=Rotation.from_matrix(R@m['dR']@native[:3,:3].T).as_rotvec()
                a=self.project(shift,expected-native[:3,3])
                b=self.project(turn,expected_turn)
                out[:3,3]+=a*shift
                out[:3,:3]=Rotation.from_rotvec(b*turn).as_matrix()@native[:3,:3]
        self.previous=(stamp,out.copy())
        return out,a,b
