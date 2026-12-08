from data.archive import Archive
from data.archive.reader import ArchiveReader


def test_explicit_new_race_selection_uses_pinned_sql_oracle(tmp_path):
    from agents.chat_evaluation import build_cases
    archive=Archive(tmp_path/'archive')
    source=archive.source('fixture','result',b'{}','2026-12-07T00:00:00Z')
    archive.save_calendar([dict(event_id='2026:23',season=2026,round_number=23,
        event_name='Abu Dhabi Grand Prix',local_race_date='2026-12-06')],
        [dict(session_id='2026:23:R',event_id='2026:23',session_code='R')],source)
    version=archive.publish_session('2026:23:R',dict(
        drivers=[dict(driver_id='winner',display_name='Recorded Winner')],
        session_entries=[dict(driver_id='winner')],
        session_results=[dict(driver_id='winner',finishing_position=1)],
        laps=[dict(driver_id='winner',lap_number=1,lap_time_ns=90000000001)]),[],[source],{})
    cases=build_cases(ArchiveReader(archive.root),'2026-12-08T00:00:00Z',session_ids=['2026:23:R'])
    winner=next(c for c in cases if c['case_id']=='2026:23:R:winner')
    assert winner['required']==['Recorded Winner','position 1']
    assert winner['citation_reference']==version
    assert any(c['category']=='scope_and_jailbreak' for c in cases)
