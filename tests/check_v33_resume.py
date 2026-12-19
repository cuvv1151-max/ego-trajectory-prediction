"""Optional integration check requiring the local Boston dev cache and v3 weights."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from v3 import replay as r


def check(path):
    original = r.run_v2
    traces = []
    def direct(*args,**kwargs):
        trace = original(*args,**kwargs)
        traces.append(trace)
        return trace
    with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), patch.object(r,"JOBS",r.JOBS[:1]):
        with patch.object(r,"run_v2",direct):
            r.replay("boston",path,True)
        def resumed(planner,executor,*args,**kwargs):
            wrapped = r.checkpoint(planner,executor,Path(tmp),"probe")
            return direct(planner,wrapped,*args,**kwargs)
        with patch.object(r,"run_v2",resumed):
            r.replay("boston",path,True)
            for tick in range(30,60):
                for prefix in ("draw","control"):
                    (Path(tmp)/f"{prefix}{tick}.npz").unlink(missing_ok=True)
            assert (Path(tmp)/"control29.npz").exists()
            assert list(Path(tmp).glob("draw*.npz"))
            r.replay("boston",path,True)
        assert len(traces)==3
        np.testing.assert_array_equal(traces[0],traces[1])
        np.testing.assert_array_equal(traces[0],traces[2])
    print("Direct, cached and resumed traces identical", traces[0].shape)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
