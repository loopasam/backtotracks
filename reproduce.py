"""Back to Tracks — rebuild an instrumental from one song and two or three mix references."""
import os
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[var]='1'
import argparse
from common import *
from session import stage,transcribe,unstage
from mix import native

def options(argv=None):
    a=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    a.epilog="For a studio inventory, use python studio.py --help or pass --setup-only."
    a.add_argument('--source',type=Path,help='Song to reconstruct')
    a.add_argument('--references',nargs='+',type=Path,help='Two or three mix references')
    a.add_argument('--out',required=True,type=Path,help='New output directory')
    a.add_argument('--wavelength',type=Path,help='Wavelength executable (default WAVELENGTH_EXE or PATH)')
    sounds=a.add_mutually_exclusive_group()
    sounds.add_argument('--inventory',type=Path,help='Private studio inventory directory to use for instrument and kit trials')
    sounds.add_argument('--generated-only',action='store_true',help='Use the original fixed synthesized instruments without sound trials')
    a.add_argument('--ffmpeg',type=Path,help='Audio decoder for non-native files (default FFMPEG_EXE or PATH)')
    a.add_argument('--bpm',type=float,help='Optional external tempo hint')
    a.add_argument('--meter',type=int,help='Optional number of quarter-note beats in a bar')
    a.add_argument('--workers',type=int,choices=range(1,5),default=2)
    a.add_argument('--max-passes',type=int,default=7,help='Includes the native take')
    a.add_argument('--resume',action='store_true',help='Continue an interrupted run from the last committed checkpoint')
    a.add_argument('--step',action='store_true',help='Pause after grading one pass. Continue with orchestrate.py')
    a.add_argument('--port',type=int,help='Serve the live dashboard on localhost while this command runs')
    p=a.parse_args(argv)
    if p.max_passes<1:a.error('Set --max-passes to at least one')
    if p.step and p.generated_only:a.error('Stepping requires the adaptive studio')
    if p.bpm is not None and not 30<=p.bpm<=300:a.error('Tempo must be between 30 and 300')
    if p.meter is not None and not 2<=p.meter<=12:a.error('Meter must be between 2 and 12')
    if p.port is not None and not 1<=p.port<=65535:a.error('Invalid port')
    if p.resume:
        if p.inventory or p.generated_only:a.error('Resume uses the saved instrument bank')
        if any(v is not None for v in (p.source,p.references,p.bpm,p.meter)):a.error('A resumed run keeps its original inputs and timing')
    elif not p.source or len(p.references or []) not in (2,3):
        a.error('Provide --source and two or three tracks under --references')
    return p

def main(p):
    if p.resume and (p.out/'inputs.json').is_file():
        from orchestrate import writer
        with writer(p.out):
            return produce(p)
    return produce(p)

def produce(p):
    folder=p.out.resolve()
    if p.resume:
        if (folder/'status.json').is_file():
            require(Status(folder).data.get('mode') not in ('inventory','setup-only','sound-proposal'),
                    'Setup directories cannot be resumed as production runs.')
        require((folder/'inputs.json').is_file() and (folder/'status.json').is_file(),'No complete input snapshot')
        require(not Status(folder).data['finished'],'Finished runs are immutable. Use a new output directory.')
        unstage(folder)
    else:
        require(not folder.exists() or not any(folder.iterdir()),'Output must be empty')
    wl=None
    if not (folder/'native.json').exists() or 'soundBank' in load(folder/'native.json'):
        wl=executable('wavelength',p.wavelength)
    folder.mkdir(parents=True,exist_ok=True)
    server=None
    if p.port:
        from threading import Thread
        from serve import Monitor,ThreadingHTTPServer
        server=ThreadingHTTPServer(('127.0.0.1',p.port),Monitor)
        server.directory=folder
        Thread(target=server.serve_forever,daemon=True).start()
        print(f'http://127.0.0.1:{p.port}/',flush=True)
    try:
        if not p.resume:
            if not p.generated_only:
                from studio_loop import inventory
                inventory(folder,wl,p.inventory)
            stage(folder,p.source,p.references,p.ffmpeg,p.bpm,p.meter,p.max_passes if p.step else None)
        if not (folder/'plan.json').is_file():transcribe(folder)
        if not (folder/'native.json').exists():
            partial=folder/'Wavelength'
            if partial.exists():
                require(p.resume,'Uncommitted native files')
                # Retain any partial studio assets before rebuilding.
                import uuid
                partial.rename(folder/('interrupted-'+uuid.uuid4().hex))
            if 'inventoryHash' in load(folder/'inputs.json'):
                from studio_loop import initialize
                initialize(folder,wl)
            else:
                native(folder,wl)
        if (folder/'selection.json').is_file():
            p.max_passes=len(Status(folder).data['passes'])
        from tuning import tune
        if p.step:
            selected=tune(folder,p.max_passes,p.workers,wl,step=True)
            print('Current winner',selected,flush=True)
        else:
            selected=tune(folder,p.max_passes,p.workers,wl)
            print('Selected pass',selected,folder/'master.wav',flush=True)
    except (Exception,KeyboardInterrupt) as exc:
        Status(folder).update('Paused',str(exc) or 'Interrupted')
        raise
    finally:
        if server:
            server.shutdown()
            server.server_close()

if __name__=='__main__':
    if '--setup-only' in sys.argv[1:]:
        import studio
        settings=studio.options([v for v in sys.argv[1:] if v!='--setup-only'])
        raise SystemExit(0 if studio.main(settings)['ready'] else 2)
    main(options())
