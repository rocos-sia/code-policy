"""L1. A single bounded interface shared with the public V7 program grammar."""
import numpy as np
from ..v7 import student


def motion(speed,margin,*,crawl=None,zone=0.,amplitude=None,retreat='reverse',model=None):
    p=student.program(model or student.constant(margin),speed,retreat=retreat)
    if not (0 <= margin <= .060 and 0 <= zone <= .07 and
            .001 <= (crawl or speed) <= speed and (amplitude is None or .002<=amplitude<=.18)):
        raise ValueError('invalid action envelope')
    return dict(p,margin=float(margin),crawl=float(crawl or speed),zone=float(zone),amplitude=amplitude)


def limit(p,request):
    speed=min(p['speed'],request)
    return dict(p,speed=speed,crawl=min(speed,p.get('crawl',speed)))


class Controller(student.Controller):
    def __init__(self,program):
        super().__init__(dict(program))
        self.contact_tip=None
        self.commands=[]
        self.thresholds=[]

    def __call__(self,o):
        p=self.p
        speed=p['speed']
        current=p['model']
        if self.history and self.phase < 3:
            left=float(np.subtract(o['pivot'],o['tip']) @ self.u)
            if left < p.get('zone',0):
                p['speed']=p.get('crawl',speed)
            if o['force']>.04 and self.contact_tip is None:
                self.contact_tip=np.asarray(o['tcp'])
            if self.contact_tip is not None and p.get('amplitude') is not None:
                if float((np.asarray(o['tcp'])-self.contact_tip)@self.u)>=p['amplitude']:
                    # End a micro-probe by reversing, even far from the goal.
                    self.release=None
                    self.target=np.asarray(o['tcp'])-.045*self.u
                    self.phase=3
        self.commands.append(p['speed'])
        cmd=super().__call__(o)
        self.thresholds.append(float(np.clip(student.predict(current,student.velocity(self.history))[0],0,.060)))
        p['speed']=speed
        return cmd
