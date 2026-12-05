-- Coaches look after the team, 0018 (run after stub_supabase.sql and every migration).
-- Users: a = creator (coach), b and c = players, d = a player a makes coach.
insert into auth.users values ('bbbbbbbb-0000-0000-0000-000000000001'), ('bbbbbbbb-0000-0000-0000-000000000002'), ('bbbbbbbb-0000-0000-0000-000000000003'), ('bbbbbbbb-0000-0000-0000-000000000004') on conflict do nothing;
insert into public.profiles (user_id, username, number) values ('bbbbbbbb-0000-0000-0000-000000000001', 'ad_a', 1), ('bbbbbbbb-0000-0000-0000-000000000002', 'ad_b', 2), ('bbbbbbbb-0000-0000-0000-000000000003', 'ad_c', 3), ('bbbbbbbb-0000-0000-0000-000000000004', 'ad_d', 4);
set role authenticated;

set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000001';
select id as team_id, code as old_code from public.create_team('Admin FC', true) \gset
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000002';
select count(*) from public.join_team(:'old_code');
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000003';
select count(*) from public.join_team(:'old_code');
insert into public.team_posts (team_id, user_id, day, kind, title, minutes) values (:'team_id', 'bbbbbbbb-0000-0000-0000-000000000003', current_date, 'gym', 'C post', 40);
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000004';
select count(*) from public.join_team(:'old_code');
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000001';
select public.set_team_role(:'team_id', 'bbbbbbbb-0000-0000-0000-000000000004', 'coach');

-- a player can't remove anyone or change the code
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000002';
select public.remove_team_member(:'team_id', 'bbbbbbbb-0000-0000-0000-000000000003') as player_removes;     -- f
select public.new_team_code(:'team_id') is null as player_new_code_null;                                     -- t

-- a coach (not the creator) removes a player (their post goes too), but not the creator or themselves
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000004';
select public.remove_team_member(:'team_id', 'bbbbbbbb-0000-0000-0000-000000000003') as coach_removes_c;    -- t
select public.remove_team_member(:'team_id', 'bbbbbbbb-0000-0000-0000-000000000001') as coach_removes_a;    -- f
select public.remove_team_member(:'team_id', 'bbbbbbbb-0000-0000-0000-000000000004') as removes_self;       -- f
select count(*) as posts_left from public.team_posts;                                                        -- 0
select public.new_team_code(:'team_id') as new_code \gset
select :'new_code' <> :'old_code' and :'new_code' ~ '^[A-HJ-NP-Z2-9]{6}$' as code_changed;                   -- t

-- the removed player sees nothing; the old code no longer works, the new one does
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000003';
select count(*) as c_sees_team from public.teams;                                                            -- 0
select count(*) as old_code_joins from public.join_team(:'old_code');                                        -- 0
select count(*) as new_code_joins from public.join_team(:'new_code');                                        -- 1

-- the creator removes a coach
set request.jwt.claim.sub = 'bbbbbbbb-0000-0000-0000-000000000001';
select public.remove_team_member(:'team_id', 'bbbbbbbb-0000-0000-0000-000000000004') as creator_removes_coach; -- t
select count(*) as members_now from public.team_members;                                                     -- 3 (a, b, c)
reset role;
