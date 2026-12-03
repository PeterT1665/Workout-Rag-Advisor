-- Teams rules, 0017 (run after stub_supabase.sql and every migration). \set ON_ERROR_STOP is off: lines marked ERROR must fail.
-- Users: a = creator (coach), b = joins with the code, c = outsider. Nobody is friends.
insert into auth.users values ('aaaaaaaa-0000-0000-0000-000000000001'), ('aaaaaaaa-0000-0000-0000-000000000002'), ('aaaaaaaa-0000-0000-0000-000000000003') on conflict do nothing;
insert into public.profiles (user_id, username, number) values ('aaaaaaaa-0000-0000-0000-000000000001', 'tm_a', 1), ('aaaaaaaa-0000-0000-0000-000000000002', 'tm_b', 2), ('aaaaaaaa-0000-0000-0000-000000000003', 'tm_c', 3);
set role authenticated;

set request.jwt.claim.sub = 'aaaaaaaa-0000-0000-0000-000000000001';
select name, length(code) from public.create_team('Sunday FC', true);                                                 -- Sunday FC | 6
select public.create_team('x', true);                                                                                   -- ERROR: name too short
insert into public.team_cards (user_id, data) values ('aaaaaaaa-0000-0000-0000-000000000001', '{"log":[]}');
select code as team_code from public.teams \gset

set request.jwt.claim.sub = 'aaaaaaaa-0000-0000-0000-000000000002';
select count(*) as b_sees_teams_before from public.teams;                                                               -- 0
select count(*) as wrong_code from public.join_team('ZZZZZZ');                                                          -- 0
select name from public.join_team(lower(:'team_code'));                                                                 -- Sunday FC (any case)
select count(*) as join_again from public.join_team(:'team_code');                                                      -- 1 (no error)
select count(*) as b_sees_profiles from public.profiles;                                                                -- 2: teammate, not a friend
select count(*) as b_sees_a_card from public.team_cards;                                                                -- 1
insert into public.team_posts (team_id, user_id, day, kind, title, minutes) select id, 'aaaaaaaa-0000-0000-0000-000000000002', current_date, 'gym', 'Upper', 50 from public.teams;
insert into public.team_posts (team_id, user_id, day, kind, title, minutes) select id, 'aaaaaaaa-0000-0000-0000-000000000001', current_date, 'gym', 'x', 1 from public.teams; -- ERROR: not as someone else
select public.set_team_role((select id from public.teams), 'aaaaaaaa-0000-0000-0000-000000000002', 'coach');          -- f: only the creator

set request.jwt.claim.sub = 'aaaaaaaa-0000-0000-0000-000000000003';
select (select count(*) from public.teams) t, (select count(*) from public.team_posts) p, (select count(*) from public.team_cards) c, (select count(*) from public.profiles) pr; -- 0 0 0 1
insert into public.team_posts (team_id, user_id, day, kind, title, minutes) values ((select id from public.teams limit 1), 'aaaaaaaa-0000-0000-0000-000000000003', current_date, 'gym', 'x', 1); -- ERROR: not a member

set request.jwt.claim.sub = 'aaaaaaaa-0000-0000-0000-000000000001';
with d as (delete from public.team_posts returning 1) select count(*) as a_deletes_b_post from d;                       -- 0: nobody removes others' posts
select public.set_team_role((select id from public.teams), 'aaaaaaaa-0000-0000-0000-000000000002', 'coach');          -- t
select role, count(*) from public.team_members group by role;                                                           -- coach | 2
delete from public.team_members where user_id = 'aaaaaaaa-0000-0000-0000-000000000001';
set request.jwt.claim.sub = 'aaaaaaaa-0000-0000-0000-000000000002';
delete from public.team_members where user_id = 'aaaaaaaa-0000-0000-0000-000000000001';                               -- DELETE 0: only yourself
delete from public.team_members where user_id = 'aaaaaaaa-0000-0000-0000-000000000002';
reset role;
select count(*) as teams_after_all_left from public.teams;                                                              -- 0
