"""Optional local OMP transport smoke: no model, tools, credentials or real profile."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import openai_server as api


def main(exe):
    wire=[]
    original=api.validate
    def record(data,model):
        out=original(data,model)
        wire.append(out[0].splitlines()[0].split()[7])
        return out
    api.validate=record
    worker=api.Worker([sys.executable,'-u',str(ROOT/'tests'/'fake_api_worker.py')])
    server=api.create_server('127.0.0.1',0,api.MODEL,None,worker)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory(prefix='qraft-sampling-omp-') as tmp:
            profile=Path(tmp)
            (profile/'models.yml').write_text(f'''providers:
  qraft-smoke:
    baseUrl: http://127.0.0.1:{server.server_address[1]}/v1
    auth: none
    api: openai-completions
    models:
      - id: {api.MODEL}
        name: Qraft Smoke
        reasoning: true
        thinking:
          mode: effort
          efforts: [low, high, xhigh]
          defaultLevel: high
          requiresEffort: false
        input: [text]
        supportsTools: false
        contextWindow: 8192
        maxTokens: 32
        cost: {{input: 0, output: 0, cacheRead: 0, cacheWrite: 0}}
        compat:
          thinkingFormat: qwen
          reasoningDisableMode: qwen-enable-thinking-false
          qwenTemplateReasoningEffort: true
          supportsReasoningEffort: true
          reasoningContentField: reasoning_content
          supportsStore: false
          supportsDeveloperRole: false
          maxTokensField: max_tokens
''',encoding='utf-8')
            env={k:v for k,v in os.environ.items() if not any(x in k.upper() for x in ('API_KEY','AUTH_TOKEN','OAUTH_TOKEN','ACCESS_TOKEN','GITHUB_TOKEN','OMP_PROFILE'))}
            env['PI_CODING_AGENT_DIR']=str(profile)
            for effort in ('off','low','high','xhigh'):
                before=len(wire)
                flags=['--model',f'qraft-smoke/{api.MODEL}','--thinking',effort,'--no-tools','--no-extensions','--no-skills','--no-session','--untrusted-project','--offline','--no-judge','--no-spotlight','--system-prompt','Synthetic transport test.','--print','--print-thoughts','reason_fixture']
                run=subprocess.run([str(exe),*flags],cwd=profile,env=env,capture_output=True,timeout=45)
                assert run.returncode==0 and wire[before:]==[effort],(effort,run.stderr.decode('utf-8','replace')[-700:])
                output=run.stdout.decode('utf-8','replace')
                assert 'answer' in output and ('plan' in output)==(effort!='off'),(effort,output[-600:])
                print(f'{effort}: request effort and answer/thought output passed',flush=True)
    finally:
        api.validate=original
        server.shutdown();server.server_close();worker.close();thread.join()


if __name__=='__main__':
    if len(sys.argv)!=2: raise SystemExit('Usage: python tests/omp_sampling_smoke.py path/to/omp.exe')
    main(Path(sys.argv[1]).resolve(strict=True))
