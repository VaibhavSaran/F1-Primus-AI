from agents.provider_evaluation import grade


def test_benchmark_cases_require_unique_ids_and_explicit_split(tmp_path):
    import json
    from agents.provider_evaluation import load_cases
    path = tmp_path/'cases.json'
    path.write_text(json.dumps({'split':'holdout','cases':[
        {'id':'race','prompt':'Who won this F1 race?','require':['Winner']},
        {'id':'race','prompt':'Who won this F1 race?','require':['Winner']}]}))
    import pytest
    with pytest.raises(ValueError, match='unique'):
        load_cases(path)
    path.write_text(json.dumps({'cases':[{'id':'one','prompt':'F1 results?'}]}))
    with pytest.raises(ValueError, match='split'):
        load_cases(path)


def test_relevant_words_in_answer_do_not_pass_wrong_source():
    response={'status':'answered','answer':'Graining and blistering [W1]',
              'citations':[dict(id='W1',kind='web',url='https://www.fia.com/safety',title='Safety',cited_text='A safety car was used.')]}
    result=grade(dict(require=('graining','blistering'),source_terms=('tyre','graining')),response)
    assert not result['passed'] and not result['checks']['source_relevance']


def test_untrusted_citation_domain_fails_quality_check():
    response={'status':'answered','answer':'Tyre graining [W1]',
              'citations':[dict(id='W1',kind='web',url='https://example.com/tyres',title='Tyre graining',cited_text='Tyre graining') ]}
    assert not grade(dict(source_terms=('tyre','graining')),response)['passed']


def test_judge_never_receives_forecast_payload():
    from agents.provider_evaluation import judge_public_web_case
    assert judge_public_web_case(None,None,None,{'id':'forecast'},
                                {'status':'answered','answer':'PRIVATE NUMBERS'}) is None


def test_judge_grounding_summary_cannot_hide_unsupported_finding(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from agents.provider_evaluation import judge_public_web_case
    from security.access import Principal
    from security.limits import SQLiteLimiter
    monkeypatch.setattr('agents.provider_evaluation.fetch_public_article',lambda url:{'url':url,'status':'retrieved','text':'Public source text'})
    limiter=SQLiteLimiter(tmp_path/'judge.sqlite3')
    limiter.configure_budget(Principal('ops','operator'),daily_micro=500000,monthly_micro=500000)
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=100,output_tokens=100),
            content=[SimpleNamespace(type='tool_use',name='record_judgment',input=dict(answered_question=True,
                source_relevance=True,source_quality=True,year_race_session_match=True,citation_grounding=True,
                findings=['The FIA timetable assertion is uncited.']))])
    provider=SimpleNamespace(model_id='claude-sonnet-5-5',client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    judgment=judge_public_web_case(provider,limiter,Principal('local','ai_user'),
        dict(id='no-sprint',prompt='Public F1 question'),dict(status='answered',answer='Public answer',citations=[]))
    assert not judgment['citation_grounding'] and not judgment['passed']
    assert 'tool_choice' not in calls[0]
    assert calls[0]['thinking']=={'type':'between_tools'}


def test_judge_repeats_have_unique_leases_and_cannot_replay_paid_calls(tmp_path):
    from types import SimpleNamespace
    import pytest
    from agents.provider_evaluation import judge_public_web_case
    from security.access import Principal
    from security.limits import SQLiteLimiter
    calls=[]
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(usage=SimpleNamespace(input_tokens=100,output_tokens=100),
            content=[SimpleNamespace(type='tool_use',name='record_judgment',input=dict(
                answered_question=True,source_relevance=True,source_quality=True,
                year_race_session_match=True,citation_grounding=True,findings=[]))])
    provider=SimpleNamespace(model_id='fixture',client=SimpleNamespace(messages=SimpleNamespace(create=create)))
    limiter=SQLiteLimiter(tmp_path/'limits.sqlite3')
    limiter.configure_budget(Principal('ops','operator'),daily_micro=500000,monthly_micro=500000)
    principal=Principal('local','ai_user');case={'id':'no-sprint','prompt':'F1 weekend format?'}
    response={'status':'answered','answer':'Public answer','citations':[]}
    for attempt in ('first','second'):
        assert judge_public_web_case(provider,limiter,principal,case,response,attempt_id=attempt)['passed']
    with pytest.raises(ValueError,match='replay'):
        judge_public_web_case(provider,limiter,principal,case,response,attempt_id='first')
    assert len(calls)==2


def test_forecast_fixture_copy_is_readonly_owner_and_event_scoped(tmp_path):
    import json,sqlite3
    from hashlib import sha256
    from agents.provider_evaluation import seed_evaluation_forecasts
    from monitoring import TrackingStore
    source=tmp_path/'original.sqlite3'
    with sqlite3.connect(source) as db:
        db.execute('CREATE TABLE forecasts(payload TEXT,run_id TEXT)')
        for identity,owner,event in [('mine','local','2026:19'),('other','someone','2026:19'),('unselected','local','2026:1')]:
            db.execute('INSERT INTO forecasts VALUES(?,?)',(json.dumps(dict(run_id=identity,owner_id=owner,event_id=event)),identity))
    before=sha256(source.read_bytes()).hexdigest()
    store=TrackingStore(tmp_path/'isolated.sqlite3')
    assert seed_evaluation_forecasts(source,store,{'2026:19'})==1
    assert [r['run_id'] for r in store._all('forecasts')]==['mine']
    assert sha256(source.read_bytes()).hexdigest()==before
