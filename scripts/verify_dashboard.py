"""Check algorithm selection against saved analysis and run the Streamlit UI."""
import json
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def verify(base):
    analysis = base / 'analysis'
    summary = json.loads((analysis / 'summary.json').read_text(encoding='utf-8'))
    app = AppTest.from_file(str(ROOT / 'app.py')).run(timeout=60)
    assert not app.exception, [e.message for e in app.exception]
    app.radio(key='dashboard_page').set_value('Phân tích topic').run(timeout=60)
    app.sidebar.text_input[0].set_value(str(base)).run(timeout=60)
    assert not app.exception, [e.message for e in app.exception]
    checked = []
    for record in summary['comparisons']:
        key = record['algorithm_key']
        if record['status'] not in ('COMPLETED', 'TRUNCATED'):
            continue
        graph = nx.read_gexf(analysis / f'topic_network_{key}.gexf')
        members = pd.read_csv(analysis / f'topic_communities_{key}.csv')
        labels = dict(zip(members.topic, members.community))
        assert set(labels) == set(graph)
        assert all(int(graph.nodes[n]['community']) == labels[n] for n in graph)
        groups = [set(group.topic) for _, group in members.groupby('community')]
        q = nx.community.modularity(graph, groups, weight='weight') if graph.number_of_edges() else 0.0
        assert abs(q - record['modularity']) < 1e-10
        app.selectbox(key='community_algorithm').select(key).run(timeout=60)
        assert not app.exception, [e.message for e in app.exception]
        assert app.metric[3].value == str(len(groups))
        if record['status'] == 'TRUNCATED':
            assert any('chưa xét hết' in warning.value for warning in app.warning)
        assert any(record['algorithm'] in caption.value for caption in app.caption)
        checked.append({'algorithm': key, 'status': record['status'], 'communities': len(groups), 'modularity': q})
    assert len(checked) == 4, 'Expected all four algorithms available'
    report = {'status': 'PASS', 'data_source': summary['source'],
              'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'checks': checked}
    (analysis / 'dashboard_verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    import sys
    verify(Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / 'data').resolve())
