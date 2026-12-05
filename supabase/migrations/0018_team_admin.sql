-- Teams: coaches look after the team (field note 93). A coach removes a player and gets the team a new code (the old one
-- stops working at once). The creator can also remove coaches; nobody removes the creator. A removed member's posts
-- leave that team's feed with them (their photos stay in their own private folder, which teammates can no longer read).

create or replace function public.is_team_coach(t uuid, u uuid)
returns boolean language sql stable security definer set search_path = ''
as $$ select exists (select 1 from public.team_members m where m.team_id = t and m.user_id = u and m.role = 'coach') $$;
revoke execute on function public.is_team_coach(uuid, uuid) from public, anon;
grant execute on function public.is_team_coach(uuid, uuid) to authenticated;

create or replace function public.remove_team_member(p_team uuid, p_user uuid)
returns boolean
language plpgsql security definer set search_path = ''
as $$
declare
  creator uuid;
  their_role text;
begin
  if auth.uid() is null or p_user = auth.uid() then return false; end if; -- leaving yourself is Leave team
  select x.created_by into creator from public.teams x where x.id = p_team;
  if not found or p_user = creator then return false; end if;
  select m.role into their_role from public.team_members m where m.team_id = p_team and m.user_id = p_user;
  if their_role is null then return false; end if;
  if not (auth.uid() = creator or (their_role = 'player' and public.is_team_coach(p_team, auth.uid()))) then return false; end if;
  delete from public.team_posts where team_id = p_team and user_id = p_user;
  delete from public.team_members where team_id = p_team and user_id = p_user;
  return true;
end;
$$;

create or replace function public.new_team_code(p_team uuid)
returns text
language plpgsql security definer set search_path = ''
as $$
declare
  abc constant text := 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789';
  c text;
begin
  if not public.is_team_coach(p_team, auth.uid()) then return null; end if;
  loop
    c := '';
    for i in 1..6 loop c := c || substr(abc, 1 + floor(random() * length(abc))::int, 1); end loop;
    exit when not exists (select 1 from public.teams x where x.code = c);
  end loop;
  update public.teams set code = c where id = p_team;
  return c;
end;
$$;

revoke execute on function public.remove_team_member(uuid, uuid), public.new_team_code(uuid) from public, anon;
grant execute on function public.remove_team_member(uuid, uuid), public.new_team_code(uuid) to authenticated;
