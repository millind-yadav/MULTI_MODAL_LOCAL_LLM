import asyncio, sys
sys.path.insert(0, '.')
from src.llm_engine import get_llm
from langchain_core.messages import HumanMessage, SystemMessage

async def test():
    plan = get_llm(streaming=False, planning=True, model='deepseek-r1:1.5b')
    ans  = get_llm(streaming=True,  model='deepseek-r1:1.5b')

    print("=== PLANNING invoke() ===")
    try:
        r = plan.invoke([SystemMessage(content="Reply with: Done"), HumanMessage(content="What is 2+2?")])
        print("OK:", repr(r.content[:80]))
    except Exception as e:
        print("FAIL:", e)

    print()
    print("=== ANSWER astream() ===")
    try:
        buf = []
        async for chunk in ans.astream([HumanMessage(content="What is 2+2?")]):
            rc = (chunk.additional_kwargs or {}).get('reasoning_content', '')
            if rc: buf.append(f"[think]{rc[:20]}")
            elif chunk.content: buf.append(chunk.content[:20])
        print("OK, chunks:", len(buf), "sample:", buf[:3])
    except Exception as e:
        print("FAIL:", e)

asyncio.run(test())
