-- Teams (Batch C, field note 87). Anyone with a username can create a team (name + a 6-letter code); anyone with the code
-- joins. A player can be in several teams. Roles: coach or player; the creator picks theirs and can make others coaches.
-- Team feed: posts from finished sessions (photo, minutes, key stats, reps log). Nobody removes another player's post.
-- Teammates see each other's profile like friends do, plus a teammates-only card (the 6 test results, the log, body).

-- ---------- tables ----------
create table if not exists public.teams (
  id uuid primary key default gen_random_uuid(),
  name text not null check (char_length(trim(name)) between 2 and 40),
  code text not null unique check (code ~ '^[A-HJ-NP-Z2-9]{6}$'),
  created_by uuid references public.profiles (user_id) on delete set null,
  created_at timestamptz not null default now()
);
alter table public.teams enable row level security;

create table if not exists public.team_members (
  team_id uuid not null references public.teams (id) on delete cascade,
  user_id uuid not null references public.profiles (user_id) on delete cascade,
  role text not null default 'player' check (role in ('coach', 'player')),
  joined_at timestamptz not null default now(),
  primary key (team_id, user_id)
);
create index if not exists team_members_user on public.team_members (user_id);
alter table public.team_members enable row level security;

create table if not exists public.team_posts (
  id uuid primary key default gen_random_uuid(),
  team_id uuid not null references public.teams (id) on delete cascade,
  user_id uuid not null references public.profiles (user_id) on delete cascade,
  created_at timestamptz not null default now(),
  day date not null,
  kind text not null check (kind in ('football', 'gym', 'home', 'recovery', 'match')),
  title text not null check (char_length(title) <= 60),
  minutes smallint not null check (minutes between 0 and 600),
  -- { stats: [{ k, v }] (up to 4 key numbers), log: [{ n, d }] (exercise or drill count, its sets / number), effort }
  body jsonb not null default '{}'::jsonb check (jsonb_typeof(body) = 'object' and pg_column_size(body) < 4000),
  photo_path text check (photo_path is null or char_length(photo_path) <= 200)
);
create index if not exists team_posts_feed on public.team_posts (team_id, created_at desc);
alter table public.team_posts enable row level security;

-- What only teammates see: the raw results of the 6 rating tests, the training log, body. Published by the app.
create table if not exists public.team_cards (
  user_id uuid primary key references public.profiles (user_id) on delete cascade,
  data jsonb not null default '{}'::jsonb check (jsonb_typeof(data) = 'object' and pg_column_size(data) < 12000),
  updated_at timestamptz not null default now()
);
alter table public.team_cards enable row level security;

-- ---------- helpers (security definer, so policies don't recurse into team_members' own policy) ----------
create or replace function public.in_team(t uuid, u uuid)
returns boolean language sql stable security definer set search_path = ''
as $$ select exists (select 1 from public.team_members m where m.team_id = t and m.user_id = u) $$;

create or replace function public.same_team(a uuid, b uuid)
returns boolean language sql stable security definer set search_path = ''
as $$
  select exists (select 1 from public.team_members x join public.team_members y on y.team_id = x.team_id
                 where x.user_id = a and y.user_id = b)
$$;

-- For storage paths: the folder name is the owner's id as text.
create or replace function public.same_team_folder(a uuid, folder text)
returns boolean language sql stable security definer set search_path = ''
as $$
  select exists (select 1 from public.team_members x join public.team_members y on y.team_id = x.team_id
                 where x.user_id = a and y.user_id::text = folder)
$$;

revoke execute on function public.in_team(uuid, uuid), public.same_team(uuid, uuid), public.same_team_folder(uuid, text) from public, anon;
grant execute on function public.in_team(uuid, uuid), public.same_team(uuid, uuid), public.same_team_folder(uuid, text) to authenticated;

-- ---------- create, join, roles ----------
-- Creates the team with a fresh code; the creator joins as coach or player.
create or replace function public.create_team(p_name text, p_coach boolean)
returns table (id uuid, name text, code text)
language plpgsql security definer set search_path = ''
as $$
#variable_conflict use_column
declare
  abc constant text := 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  c text;
  t uuid;
begin
  if auth.uid() is null then raise exception 'not signed in'; end if;
  if not exists (select 1 from public.profiles p where p.user_id = auth.uid()) then raise exception 'no_profile'; end if;
  if (select count(*) from public.teams x where x.created_by = auth.uid()) >= 10 then raise exception 'too_many_teams'; end if;
  loop
    c := '';
    for i in 1..6 loop c := c || substr(abc, 1 + floor(random() * length(abc))::int, 1); end loop;
    exit when not exists (select 1 from public.teams x where x.code = c);
  end loop;
  insert into public.teams (name, code, created_by) values (trim(p_name), c, auth.uid()) returning teams.id into t;
  insert into public.team_members (team_id, user_id, role) values (t, auth.uid(), case when p_coach then 'coach' else 'player' end);
  return query select t, trim(p_name), c;
end;
$$;

-- Joins by code (any case, spaces ignored) as a player. Joining a team you're in already is fine.
create or replace function public.join_team(p_code text)
returns table (id uuid, name text)
language plpgsql security definer set search_path = ''
as $$
#variable_conflict use_column
declare t public.teams;
begin
  if auth.uid() is null then raise exception 'not signed in'; end if;
  if not exists (select 1 from public.profiles p where p.user_id = auth.uid()) then raise exception 'no_profile'; end if;
  select * into t from public.teams x where x.code = upper(replace(p_code, ' ', ''));
  if t.id is null then return; end if;
  if (select count(*) from public.team_members m where m.team_id = t.id) >= 60 then raise exception 'team_full'; end if;
  insert into public.team_members (team_id, user_id) values (t.id, auth.uid()) on conflict do nothing;
  return query select t.id, t.name;
end;
$$;

-- Only the team's creator changes roles (making someone a coach, or back to player).
create or replace function public.set_team_role(p_team uuid, p_user uuid, p_role text)
returns boolean
language plpgsql security definer set search_path = ''
as $$
begin
  if p_role not in ('coach', 'player') then return false; end if;
  if not exists (select 1 from public.teams x where x.id = p_team and x.created_by = auth.uid()) then return false; end if;
  update public.team_members set role = p_role where team_id = p_team and user_id = p_user;
  return found;
end;
$$;

revoke execute on function public.create_team(text, boolean), public.join_team(text), public.set_team_role(uuid, uuid, text) from public, anon;
grant execute on function public.create_team(text, boolean), public.join_team(text), public.set_team_role(uuid, uuid, text) to authenticated;

-- The last member out takes the team (and its feed) with them.
create or replace function public.team_members_after_delete()
returns trigger language plpgsql security definer set search_path = ''
as $$
begin
  delete from public.teams x where x.id = old.team_id and not exists (select 1 from public.team_members m where m.team_id = old.team_id);
  return old;
end;
$$;
drop trigger if exists team_members_after_delete on public.team_members;
create trigger team_members_after_delete after delete on public.team_members
  for each row execute function public.team_members_after_delete();

-- ---------- policies ----------
drop policy if exists "teams: members read" on public.teams;
create policy "teams: members read" on public.teams for select to authenticated
  using (public.in_team(id, (select auth.uid())));
grant select on public.teams to authenticated;

drop policy if exists "team_members: members read" on public.team_members;
drop policy if exists "team_members: I leave" on public.team_members;
create policy "team_members: members read" on public.team_members for select to authenticated
  using (public.in_team(team_id, (select auth.uid())));
create policy "team_members: I leave" on public.team_members for delete to authenticated
  using (user_id = (select auth.uid()));
grant select, delete on public.team_members to authenticated;

drop policy if exists "team_posts: members read" on public.team_posts;
drop policy if exists "team_posts: members post" on public.team_posts;
drop policy if exists "team_posts: I delete mine" on public.team_posts;
create policy "team_posts: members read" on public.team_posts for select to authenticated
  using (public.in_team(team_id, (select auth.uid())));
create policy "team_posts: members post" on public.team_posts for insert to authenticated
  with check (user_id = (select auth.uid()) and public.in_team(team_id, (select auth.uid())));
create policy "team_posts: I delete mine" on public.team_posts for delete to authenticated
  using (user_id = (select auth.uid()));
grant select, insert, delete on public.team_posts to authenticated;

drop policy if exists "team_cards: me and teammates read" on public.team_cards;
drop policy if exists "team_cards: I write mine" on public.team_cards;
drop policy if exists "team_cards: I update mine" on public.team_cards;
create policy "team_cards: me and teammates read" on public.team_cards for select to authenticated
  using (user_id = (select auth.uid()) or public.same_team((select auth.uid()), user_id));
create policy "team_cards: I write mine" on public.team_cards for insert to authenticated
  with check (user_id = (select auth.uid()));
create policy "team_cards: I update mine" on public.team_cards for update to authenticated
  using (user_id = (select auth.uid())) with check (user_id = (select auth.uid()));
grant select, insert, update on public.team_cards to authenticated;

-- Profiles: teammates read each other like friends do (the friends leaderboard filters to friends in the app).
drop policy if exists "profiles: me and my friends read" on public.profiles;
drop policy if exists "profiles: me, friends and teammates read" on public.profiles;
create policy "profiles: me, friends and teammates read" on public.profiles for select to authenticated
  using (user_id = (select auth.uid()) or public.are_friends((select auth.uid()), user_id) or public.same_team((select auth.uid()), user_id));

-- Post photos live in the owner's private folder, photos/<user id>/team/<file>.jpg (the owner policies from 0002 cover
-- upload and delete); teammates may read that subfolder only.
drop policy if exists "photos: teammates read team posts" on storage.objects;
create policy "photos: teammates read team posts" on storage.objects for select to authenticated
  using (bucket_id = 'photos' and (storage.foldername(name))[2] = 'team'
         and public.same_team_folder((select auth.uid()), (storage.foldername(name))[1]));
