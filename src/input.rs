//! Controller input shared by every app: per hand, an aim ray, a grip pose and a "select" button.
//!
//! Bindings are suggested for the profiles pilot targets, so the same code works with
//! Monado's simulated controllers on Linux and Touch controllers on Quest:
//! - `/interaction_profiles/khr/simple_controller` (Monado qwerty, generic)
//! - `/interaction_profiles/oculus/touch_controller` (Quest 2/3/Pro)
//!
//! App-specific actions (thumbsticks, A/B buttons...) are left to apps for now.

use openxr as xr;

use crate::Result;
use crate::math::Pose;

pub const LEFT: usize = 0;
pub const RIGHT: usize = 1;

/// Above this trigger value, select counts as pressed.
const SELECT_THRESHOLD: f32 = 0.5;

/// One hand's state for the current frame. Poses are in the app's world (LOCAL) space.
#[derive(Clone, Copy, Debug, Default)]
pub struct Hand {
    /// Ray origin and direction: the ray points along the pose's -Z.
    pub aim: Option<Pose>,
    /// Where the controller is held.
    pub grip: Option<Pose>,
    /// Trigger (or click) amount, 0..1.
    pub select_value: f32,
    pub select: bool,
    /// `select` went down this frame.
    pub select_pressed: bool,
    /// `select` went up this frame.
    pub select_released: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Input {
    /// Indexed by [`LEFT`] / [`RIGHT`].
    pub hands: [Hand; 2],
    pub head: Option<Pose>,
}

pub(crate) struct InputActions {
    // Spaces before the action set / session they come from.
    aim_spaces: [xr::Space; 2],
    grip_spaces: [xr::Space; 2],
    view_space: xr::Space,
    select: xr::Action<f32>,
    _aim: xr::Action<xr::Posef>,
    _grip: xr::Action<xr::Posef>,
    action_set: xr::ActionSet,
    hand_paths: [xr::Path; 2],
    previous: Input,
}

impl InputActions {
    pub fn new(instance: &xr::Instance, session: &xr::Session<xr::Vulkan>) -> Result<Self> {
        let hand_paths = [
            instance.string_to_path("/user/hand/left")?,
            instance.string_to_path("/user/hand/right")?,
        ];
        let action_set = instance.create_action_set("pilot", "pilot input", 0)?;
        let select = action_set.create_action::<f32>("select", "Select", &hand_paths)?;
        let aim = action_set.create_action::<xr::Posef>("aim", "Aim pose", &hand_paths)?;
        let grip = action_set.create_action::<xr::Posef>("grip", "Grip pose", &hand_paths)?;

        let path = |p: &str| instance.string_to_path(p);
        let suggest = |profile: &str, select_input: &str| -> Result<()> {
            let mut bindings = Vec::new();
            for side in ["left", "right"] {
                bindings.push(xr::Binding::new(&select, path(&format!("/user/hand/{side}/input/{select_input}"))?));
                bindings.push(xr::Binding::new(&aim, path(&format!("/user/hand/{side}/input/aim/pose"))?));
                bindings.push(xr::Binding::new(&grip, path(&format!("/user/hand/{side}/input/grip/pose"))?));
            }
            instance.suggest_interaction_profile_bindings(path(profile)?, &bindings)?;
            Ok(())
        };
        suggest("/interaction_profiles/khr/simple_controller", "select/click")?;
        suggest("/interaction_profiles/oculus/touch_controller", "trigger/value")?;

        session.attach_action_sets(&[&action_set])?;

        let space = |action: &xr::Action<xr::Posef>, i: usize| action.create_space(session, hand_paths[i], xr::Posef::IDENTITY);
        let aim_spaces = [space(&aim, LEFT)?, space(&aim, RIGHT)?];
        let grip_spaces = [space(&grip, LEFT)?, space(&grip, RIGHT)?];
        let view_space = session.create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)?;

        Ok(Self {
            aim_spaces,
            grip_spaces,
            view_space,
            select,
            _aim: aim,
            _grip: grip,
            action_set,
            hand_paths,
            previous: Input::default(),
        })
    }

    /// Syncs actions and locates everything at `time`, relative to `base`.
    pub fn update(&mut self, session: &xr::Session<xr::Vulkan>, base: &xr::Space, time: xr::Time) -> Result<Input> {
        session.sync_actions(&[(&self.action_set).into()])?;

        let locate = |space: &xr::Space| -> Result<Option<Pose>> {
            let loc = space.locate(base, time)?;
            let valid = xr::SpaceLocationFlags::POSITION_VALID | xr::SpaceLocationFlags::ORIENTATION_VALID;
            Ok(loc.location_flags.contains(valid).then(|| loc.pose.into()))
        };

        let mut input = Input { head: locate(&self.view_space)?, ..Default::default() };
        for i in [LEFT, RIGHT] {
            let state = self.select.state(session, self.hand_paths[i])?;
            let value = if state.is_active { state.current_state } else { 0.0 };
            let was = self.previous.hands[i].select;
            let now = value > SELECT_THRESHOLD;
            input.hands[i] = Hand {
                aim: locate(&self.aim_spaces[i])?,
                grip: locate(&self.grip_spaces[i])?,
                select_value: value,
                select: now,
                select_pressed: now && !was,
                select_released: !now && was,
            };
        }
        self.previous = input;
        Ok(input)
    }
}
